import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch
from contextlib import ExitStack, nullcontext

import torch
import models
import test_infrastructure as fixtures
from audio_utils import atomic_json_save
from benchmark_workflow import digest
from dev_architecture_pilot import MODEL_ORDER, SETTINGS
from dev_architecture_train import CORE, PROJECT, cpu_audit, pin_initial_weights, validate_pilot
from dev_lr_trial import train_trial_model
from dev_pilot import FrameSelection
from packed_dataset import sha256
from process_monitor import Monitor
from train_utils import train_model


class ArchitectureTrainingTests(unittest.TestCase):
    def test_external_manifest_must_match_original_evaluation(self):
        from architecture_external import check_reference_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prepared=root/'prepared';prepared.mkdir();reference=root/'reference';reference.mkdir()
            atomic_json_save(dict(complete=True),prepared/'manifest.json')
            atomic_json_save(dict(manifest=sha256(prepared/'manifest.json')),reference/'identity.json')
            check_reference_manifest(prepared,reference)
            atomic_json_save(dict(complete=True,changed=True),prepared/'manifest.json')
            with self.assertRaisesRegex(ValueError,'differs'):
                check_reference_manifest(prepared,reference)

    def test_queue_order_stop_identity_and_no_test_access(self):
        from dev_architecture_train import train_queue
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest=root/'manifest.json';atomic_json_save({},manifest)
            samples=root/'samples.json';atomic_json_save([],samples)
            data={}
            for split,length in (('train',1572472),('val',200261)):
                path=root/'dev'/'packed'/split/'manifest.json';path.parent.mkdir(parents=True)
                atomic_json_save({},path)
                item=MagicMock();item.__len__.return_value=length;item.group_ids={split}
                item.assert_unchanged=Mock()
                item.checkpoint_signature=split;item.path=path;data[split]=item
            reference=root/'dev'/'experiments'/'reference';reference.mkdir(parents=True)
            atomic_json_save(dict(signatures=dict(train='train',val='val')),reference/'experiment.json')
            config=dict(root=str(root),device='cpu',reserve_gib=0,epochs=5,seed=42,learning_rate=.0003,
                        weight_decay=0,checkpoint_every_steps=1000,chunks=[dict(id='synthtab_dev',manifest=str(manifest))],
                        artifact_examples=str(samples),reference_experiment='reference')
            events=[];stopped=[False]
            def train(c,d,e,f,n,m,cohort,progress):
                events.append(n)
                if stopped[0]:
                    m.stopping=lambda:True
                return dict(model=n,initial_state_sha256='initial')
            pilot=dict(reports=[dict(model=n,estimated_train_5_epochs_seconds=100,estimated_val_5_epochs_seconds=10) for n in MODEL_ORDER])
            with ExitStack() as stack:
                for symbol,value in (('acceptance_tests',Mock()),('keep_awake',nullcontext),
                                     ('chunk_datasets',Mock(return_value=data)),('validate_pilot',Mock(return_value=pilot)),
                                     ('PackedDataset',lambda d,p:d),('source_identities',Mock(return_value=[])),
                                     ('reference_files',Mock(return_value={})),('fixed_validation_samples',Mock(return_value=[])),
                                     ('train_trial_model',train),('compare_histories',Mock()),('project_event',Mock()),
                                     ('pin_initial_weights',Mock(return_value='initial')),
                                     ('cpu_audit',Mock(side_effect=lambda *a,**k:events.append('audit') or dict(complete=True,findings=[]))),
                                     ('checkpoint_model',Mock(return_value=(Mock(),dict(history=[dict(validation={})])))),
                                     ('evaluate_strings',Mock(side_effect=lambda *a:events.append('val') or {}))):
                    stack.enter_context(patch('dev_architecture_train.'+symbol,value))
                stack.enter_context(patch('architecture_external.evaluate_guitarset',side_effect=lambda *a:events.append('guitarset') or root/'external'))
                stack.enter_context(patch('architecture_training_report.export_comparison',side_effect=lambda *a:events.append('report')))
                experiment='dev_architectures_lr0003_seed42_fixture'
                with Monitor(root/'monitor','dev_architecture_train') as monitor:
                    train_queue(config,monitor,experiment)
                self.assertEqual(events,[*MODEL_ORDER,'audit','val','val','val','val','guitarset','report'])
                metadata=json.loads((root/'dev'/'experiments'/experiment/'experiment.json').read_text())
                self.assertEqual(set(metadata['signatures']),{'train','val'})
                events.clear()
                with Monitor(root/'changed','dev_architecture_train') as monitor:
                    with self.assertRaisesRegex(ValueError,'changed'):
                        train_queue(dict(config,extra='changed'),monitor,experiment)
                self.assertEqual(events,[])
                # Stop after the first model must prevent the second model and all postprocessing.
                def stop_after_model(*args):
                    events.append(args[4]);stopped[0]=True
                    return dict(model=args[4],initial_state_sha256='initial')
                with patch('dev_architecture_train.train_trial_model',side_effect=stop_after_model), Monitor(root/'stopped','dev_architecture_train') as monitor:
                    monitor.stopping=lambda:stopped[0]
                    with self.assertRaises(InterruptedError):
                        train_queue(config,monitor,experiment+'_stop')
                self.assertEqual(events,[MODEL_ORDER[0]])

    def test_five_epochs_resume_and_completed_budget_both_models(self):
        fixture = fixtures.Acceptance();fixture.setUp()
        try:
            source,val = fixture.data()
            data = dict(train=FrameSelection(source,[0,2,2,5]),val=FrameSelection(val,[0,2,3,4]))
            config = dict(root=str(fixture.root),device='cpu',reserve_gib=0,learning_rate=.0003,checkpoint_every_steps=1)
            # Small CPU fixture only: exercise actual runner callbacks with two batches/epoch.
            def tiny_batches(*args,**kwargs):
                kwargs['batch_size'] = 2
                return train_model(*args,**kwargs)
            with patch('dev_lr_trial.train_model',side_effect=tiny_batches), patch('dev_lr_trial.project_event'):
                for name in MODEL_ORDER:
                    continuous = fixture.root/f'{name}-continuous'
                    resumed = fixture.root/f'{name}-resumed'
                    initial = pin_initial_weights(continuous,name)
                    with Monitor(fixture.root/f'{name}-monitor1','dev_training_model') as monitor:
                        reference = train_trial_model(config,data,[],continuous,name,monitor,{})
                    self.assertEqual(reference['initial_state_sha256'],initial)
                    calls = [0]
                    def first_step():
                        calls[0] += 1
                        return calls[0] == 1
                    with Monitor(fixture.root/f'{name}-stop','dev_training_model') as monitor:
                        monitor.stopping = first_step
                        with self.assertRaises(InterruptedError):
                            train_trial_model(config,data,[],resumed,name,monitor,{})
                    state = torch.load(resumed/'last_checkpoint.pt',weights_only=True)
                    self.assertEqual((state['global_step'],state['next_batch']),(1,1))
                    with Monitor(fixture.root/f'{name}-monitor2','dev_training_model') as monitor:
                        result = train_trial_model(config,data,[],resumed,name,monitor,{})
                    a = torch.load(continuous/'last_checkpoint.pt',weights_only=True)
                    b = torch.load(resumed/'last_checkpoint.pt',weights_only=True)
                    for key in ('model_state_dict','optimizer_state_dict','history','global_step','rng_state'):
                        self.assertEqual(digest(a[key]),digest(b[key]),key)
                    self.assertEqual(reference['initial_state_sha256'],result['initial_state_sha256'])
                    # The public runner always uses256; fixture checkpoints record their true test batch2.
                    nested = fixture.root/f'{name}-audit';nested.mkdir()
                    import shutil
                    shutil.copytree(resumed,nested/name)
                    audit = cpu_audit(nested,[result],{s:d.checkpoint_signature for s,d in data.items()},train_length=4,batch_size=2)
                    self.assertEqual(audit['findings'][0]['last_step'],10)
                    with Monitor(fixture.root/f'{name}-completed','dev_training_model') as monitor, patch('torch.optim.Adam.step',side_effect=AssertionError('Repeated optimizer step')):
                        restored = train_trial_model(config,data,[],resumed,name,monitor,{})
                    self.assertEqual(restored['history'],result['history'])
                    changed = dict(config,learning_rate=.001)
                    with Monitor(fixture.root/f'{name}-bad-lr','dev_training_model') as monitor:
                        with self.assertRaises(ValueError):
                            train_trial_model(changed,data,[],resumed,name,monitor,{})
                    corrupt = copy.deepcopy(result);corrupt['best_epoch']=99
                    with self.assertRaises(ValueError):
                        cpu_audit(nested,[corrupt],{s:d.checkpoint_signature for s,d in data.items()},train_length=4,batch_size=2)
        finally:
            fixture.tearDown()

    def test_pilot_admission_actual_model_settings_and_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);pilot=root/'dev'/'architecture_pilots'/'pilot';pilot.mkdir(parents=True)
            manifest=root/'manifest.json';atomic_json_save({},manifest)
            examples=root/'examples.json';atomic_json_save([],examples)
            config=dict(root=str(root),seed=42,device='cpu',chunks=[dict(id='synthtab_dev',manifest=str(manifest))],
                        group_aliases={},artifact_examples=str(examples),dataset_runtime={},learning_rate=.0003,pilot_attempt='pilot')
            signatures=dict(train='selected-train',val='selected-val')
            identity=dict(config=config,code={n:sha256(PROJECT/n) for n in CORE},manifest_sha256=sha256(manifest),
                          examples_sha256=sha256(examples),signatures=signatures)
            rows=[]
            for name in MODEL_ORDER:
                model=getattr(models,name)()
                groups=[{k:v for k,v in g.items() if k!='params'} for g in torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=0.).param_groups]
                state=dict(epoch=1,next_batch=0,global_step=128,history=[{}],model_state_dict=model.state_dict(),
                           training_config=dict(model=repr(model),batch_size=256,seed=42,silence_weight=.1,device='cpu',
                                                optimizer='torch.optim.adam.Adam',optimizer_config=groups,**signatures))
                path=pilot/(name+'.pt');torch.save(state,path)
                rows.append(dict(model=name,checkpoint=str(path),resume_verified=True,completed_restore_verified=True))
            atomic_json_save(identity,pilot/'identity.json')
            atomic_json_save(dict(complete=True,findings=[dict(model=r['model'],checkpoint_sha256=sha256(r['checkpoint']),
                                  export_rng_bn_modes_unchanged=True) for r in rows]),pilot/'audit.json')
            atomic_json_save(dict(complete=True,batch_size=256,settings=SETTINGS,reports=rows),pilot/'report.json')
            atomic_json_save(dict(indices=dict(train=[0],val=[0])),pilot/'selection.json')
            source={s:Mock(checkpoint_signature=signatures[s]) for s in signatures}
            with patch('dev_architecture_train.checked_selection'),patch('dev_pilot.FrameSelection',side_effect=lambda d,i:d):
                validate_pilot(config,source)
                with self.assertRaisesRegex(ValueError,'configuration changed'):
                    validate_pilot(dict(config,learning_rate=.001),source)
                identity['code']['models.py']='changed'
                atomic_json_save(identity,pilot/'identity.json')
                with self.assertRaisesRegex(ValueError,'code changed'):
                    validate_pilot(config,source)

    def test_report_six_models_and_agg_pdf(self):
        from architecture_training_report import export_comparison, LABELS
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'new';output.mkdir()
            names=list(LABELS)
            def row(name):
                metric=dict(active_f1=.4,loss=2.)
                return dict(model=name,history=[dict(epoch=i,train_loss=2.,validation=metric) for i in range(5)],
                            last=metric,best=metric,best_epoch=1,learning_rate=.0003,runtime=dict(phases=dict(training=10,validation=2)))
            records=[row(n) for n in names]
            per={n+'_best':dict(strings=[dict(active_f1=.4) for _ in range(6)],aggregate=dict(missed_note=1,false_note=2,wrong_fret=3)) for n in names}
            config=dict(root=str(root),reference_experiment='old',wd_reference_experiment='wd',guitarset_reference='old-eval')
            for directory,payload in ((root/'dev'/'experiments'/'old',dict(reports=records[:4])),(root/'dev'/'experiments'/'wd',dict(reports=records[:4]))):
                directory.mkdir(parents=True);atomic_json_save(payload,directory/'report.json')
            atomic_json_save(per,root/'dev'/'experiments'/'old'/'per_string.json')
            old_external=root/'guitarset'/'evaluations'/'old-eval';old_external.mkdir(parents=True)
            external=root/'guitarset'/'evaluations'/'new-eval';external.mkdir()
            def ext(name):
                return dict(variant=dict(model=name,id=name+'_lr'),metrics=dict(aggregate=dict(active_f1=.3),active_f1_ci95=[.2,.4]))
            atomic_json_save(dict(variants=[ext(n) for n in names[:4]]),old_external/'report.json')
            atomic_json_save(dict(variants=[ext(n) for n in names[4:]]),external/'report.json')
            for name in names[4:]:
                base=external/(name+'_lr')/'examples';base.mkdir(parents=True)
                atomic_json_save([dict(center_frame=63,center_seconds=1.008)],base/'examples.json')
                Image.new('RGB',(700,300),'white').save(base/'case_00.png')
            final=dict(reports=records[4:],per_string=per,guitarset_evaluation=str(external))
            export_comparison(output,config,final)
            self.assertEqual(len(json.loads((output/'comparison.json').read_text())['models']),6)
            checks=json.loads((output/'pdf_checks.json').read_text())
            self.assertEqual(checks['pages'],6)
            self.assertGreaterEqual(checks['minimum_text_pt'],11)
            self.assertTrue((output/'six_model_curves.png').exists())
