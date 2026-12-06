import json
from pathlib import Path
import tempfile
import unittest

import torch

import test_infrastructure as fixtures
from benchmark_workflow import digest
from dev_pilot import FrameSelection,select_frames
from packed_dataset import PackedDataset,prepare_packed
from process_monitor import Monitor
from train_utils import train_model
import models
from experiment_runner import MODEL_ORDER


class DevPilotTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.Acceptance()
        self.fixture.setUp()
        self.root=self.fixture.root

    def tearDown(self):
        self.fixture.tearDown()

    def pack(self,source,split):
        with Monitor(self.root/f'monitor-{split}','dev_packing') as monitor:
            path=prepare_packed(source,self.root/split,monitor,reserve_gib=0,shard_bytes=1072*5)
        return PackedDataset(source,path,max_bytes=1072*10)

    def test_exact_training_and_resume(self):
        original_train,original_val=self.fixture.data()
        packed_train=self.pack(original_train,'train')
        packed_val=self.pack(original_val,'val')
        indices=[0,2,2,5,8,1]
        expected=FrameSelection(original_train,indices)
        actual=FrameSelection(packed_train,indices)
        self.assertEqual(actual.checkpoint_signature,expected.checkpoint_signature)
        for a,b in zip(expected.__getitems__([3,1,1,0]),actual.__getitems__([3,1,1,0])):
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
        def run(data,val,directory,stopped=False):
            model,optimizer=self.fixture.model()
            phases=[]
            options=dict(num_epochs=2,checkpoint_dir=directory,batch_size=2,device='cpu',
                         on_phase=lambda stage,event:phases.append((stage,event)))
            if stopped:
                train_model(model,optimizer,data,val,should_stop=lambda:True,**options)
            history=train_model(model,optimizer,data,val,**options)
            self.assertIn(('training','start'),phases)
            self.assertIn(('validation','end'),phases)
            self.assertIn(('checkpoint','end'),phases)
            return digest([model.state_dict(),optimizer.state_dict(),history])
        reference=run(expected,original_val,self.root/'original-run')
        self.assertEqual(reference,run(actual,packed_val,self.root/'packed-run'))
        self.assertEqual(reference,run(actual,packed_val,self.root/'resumed-run',True))
        packed_train.close()
        packed_val.close()

    def test_selection_and_manifest_mutation(self):
        source,_=self.fixture.data()
        packed=self.pack(source,'train')
        self.assertEqual(select_frames(source,4,42),select_frames(source,4,42))
        self.assertEqual(packed.group_ids,source.group_ids)
        self.assertEqual(packed.split,source.split)
        with self.assertRaises(ValueError):
            select_frames(source,10000,42)
        path=packed.path
        path.write_text(path.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'manifest changed'):
            packed.assert_unchanged()
        packed.close()

    def test_four_models_packed_resume_equivalence(self):
        source,val=self.fixture.data()
        packed=self.pack(source,'four-train')
        packed_val=self.pack(val,'four-val')
        indices=[0,2,2,5]
        for name in MODEL_ORDER:
            def run(dataset,validation,label,interrupt=False):
                torch.manual_seed(42)
                model=getattr(models,name)()
                optimizer=torch.optim.Adam(model.parameters(),lr=.001)
                options=dict(num_epochs=1,batch_size=2,device='cpu',checkpoint_dir=self.root/f'{name}-{label}')
                if interrupt:
                    train_model(model,optimizer,dataset,validation,should_stop=lambda:True,**options)
                history=train_model(model,optimizer,dataset,validation,**options)
                return digest([model.state_dict(),optimizer.state_dict(),history])
            original=run(FrameSelection(source,indices),val,'original')
            self.assertEqual(original,run(FrameSelection(packed,indices),packed_val,'packed'))
            self.assertEqual(original,run(FrameSelection(packed,indices),packed_val,'resume',True))
        packed.close()
        packed_val.close()
