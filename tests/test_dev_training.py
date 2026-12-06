import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import test_infrastructure as fixtures
from audio_utils import atomic_json_save
from benchmark_workflow import digest
from dev_training import dev_train, train_one, reconcile_steps, validate_pilot
from dev_pilot import FrameSelection
from experiment_runner import MODEL_ORDER
from packed_dataset import prepare_packed, PackedDataset
from process_monitor import Monitor
from train_utils import train_model


class Probe:
    def __init__(self, stop=False):
        self.stop=stop
        self.values={}
    def update(self, **values):
        self.values.update(values)
    def event(self, *args, **values):
        pass
    def stopping(self):
        return self.stop


class DevTrainingTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.Acceptance()
        self.fixture.setUp()
        self.root=self.fixture.root
        self.source=dict(zip(('train','val'),self.fixture.data()))
        self.config=dict(root=str(self.root),device='cpu',seed=42,epochs=5,reserve_gib=0,
                         chunks=[dict(id='synthtab_dev',manifest=str(self.root/'source.json'))],artifact_examples='unused')
        atomic_json_save({},self.root/'source.json')
        self.data={}
        for split,source in self.source.items():
            with Monitor(self.root/'packing'/split,'dev_packing') as monitor:
                path=prepare_packed(source,self.root/'dev'/'packed'/split,monitor,reserve_gib=0)
            self.data[split]=PackedDataset(source,path)
        self.pilot=dict(frames_per_second=100,validation_seconds=.01)
        self.events=patch('dev_training.project_event')
        self.events.start()
    def tearDown(self):
        self.events.stop()
        for dataset in self.data.values():
            dataset.close()
        self.fixture.tearDown()

    def test_four_models_five_epochs_resume_completed(self):
        selected=dict(self.data,train=FrameSelection(self.data['train'],[i%len(self.data['train']) for i in range(257)]))
        for name in MODEL_ORDER:
            reference=self.root/name/'reference'
            resumed=self.root/name/'resumed'
            def run(folder,stop=False):
                return train_one(self.config,selected,[],folder,name,Probe(stop),{},self.pilot,lambda *args:None)
            first=run(reference)
            with self.assertRaises(InterruptedError):
                run(resumed,True)
            second=run(resumed)
            def state(folder):
                saved=torch.load(folder/'last_checkpoint.pt',weights_only=True,map_location='cpu')
                return digest([saved['model_state_dict'],saved['optimizer_state_dict'],saved['history']])
            self.assertEqual(state(reference),state(resumed))
            self.assertEqual(len(second['history']),5)
            with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Completed budget retrained')):
                run(resumed)
            self.assertEqual(first['history'],second['history'])
            self.assertEqual(len((resumed/'step_loss.jsonl').read_text().splitlines()),10)

    def test_queue_isolation_reuse_identity_and_stop(self):
        pilot=dict(attempt='fixture',reports=[dict(model=n,estimated_train_5_epochs_seconds=1,
                         estimated_val_5_epochs_seconds=1,**self.pilot) for n in MODEL_ORDER])
        with patch('dev_training.chunk_datasets',return_value=self.source) as build, \
             patch('dev_training.validate_pilot',return_value=pilot), \
             patch('dev_training.fixed_validation_samples',return_value=[]):
            with Monitor(self.root/'queue','dev_train') as monitor:
                dev_train(self.config,monitor,'test-experiment')
            self.assertEqual(build.call_args.args,(self.config['chunks'][0],self.config))
            result=json.loads((self.root/'dev'/'experiments'/'test-experiment'/'report.json').read_text())
            self.assertTrue(result['complete'])
            self.assertEqual(len(result['reports']),4)
            self.assertFalse((self.root/'queue_result.json').exists())
            self.assertFalse((self.root/'pilot_result.json').exists())
            with Monitor(self.root/'reuse','dev_train') as monitor, \
                 patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Retrained')):
                dev_train(self.config,monitor,'test-experiment')
            altered=dict(self.config,unknown_setting='changed')
            with Monitor(self.root/'changed','dev_train') as monitor:
                with self.assertRaisesRegex(ValueError,'changed'):
                    dev_train(altered,monitor,'test-experiment')
            with self.assertRaises(InterruptedError):
                dev_train(self.config,Probe(True),'stopped')
            self.assertFalse((self.root/'dev'/'experiments'/'stopped'/MODEL_ORDER[0]).exists())

    def test_step_tail_and_corrupt_line(self):
        path=self.root/'steps.jsonl'
        path.write_text('{"step":1,"loss":2}\n{"step":2,"loss":1}\n{')
        rows=reconcile_steps(path,dict(global_step=1))
        self.assertEqual(len(rows),1)
        rows=reconcile_steps(path,dict(global_step=3,epoch=0,next_batch=3,current_loss=.5))
        self.assertEqual(rows[-1]['loss'],.5)
        self.assertEqual(rows[-1]['source'],'checkpoint')

    def test_pilot_admission_rejects_mutation_and_architecture(self):
        folder=self.root/'dev'/'pilots'/'admission'
        folder.mkdir(parents=True)
        atomic_json_save(self.config,folder/'config.json')
        from audio_utils import file_identity
        import models
        indices=[0,2,3]
        selected={s:FrameSelection(d,indices) for s,d in self.source.items()}
        atomic_json_save(dict(manifest=file_identity(self.config['chunks'][0]['manifest']),
                             indices={s:indices for s in selected},
                             signatures={s:d.checkpoint_signature for s,d in selected.items()}),folder/'selection.json')
        reports=[]
        for name in MODEL_ORDER:
            torch.manual_seed(42)
            model=getattr(models,name)()
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            train_model(model,optimizer,selected['train'],selected['val'],num_epochs=1,batch_size=256,
                        device='cpu',checkpoint_dir=folder/name)
            reports.append(dict(model=name,checkpoint=str(folder/name/'last_checkpoint.pt'),
                                resume_verified=True,completed_restore_verified=True))
        result=dict(attempt='admission',complete=True,batch_size=256,reports=reports)
        atomic_json_save(result,self.root/'dev'/'pilot_result.json')
        with patch('dev_training.select_frames',return_value=indices):
            validate_pilot(self.config,self.source)
            checkpoint=Path(reports[0]['checkpoint'])
            payload=torch.load(checkpoint,weights_only=True)
            payload['training_config']['model']='changed architecture'
            torch.save(payload,checkpoint)
            with self.assertRaisesRegex(ValueError,'incompatible'):
                validate_pilot(self.config,self.source)
            atomic_json_save(dict(changed=True),self.root/'source.json')
            with self.assertRaisesRegex(ValueError,'manifest changed'):
                validate_pilot(self.config,self.source)
