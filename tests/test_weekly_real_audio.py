import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock
import numpy as np
import torch
from torch.utils.data import Dataset
from weekly_protocol import PerformerDataset,build_folds,validate_performer_pair,performer_summary,GPUBudget,POLICY
from train_utils import train_model
from benchmark_workflow import digest
from process_monitor import Monitor

torch.set_num_threads(1)

class MemoryPacked(Dataset):
    def __init__(self,count=200):
        self.source=Mock();self.source._offsets=[i*count for i in range(7)]
        self.checkpoint_signature='immutable-memory';self.changed=False
        generator=torch.Generator().manual_seed(19)
        self.features=torch.randn(6*count,1,256,generator=generator)
        self.labels=torch.randint(0,26,(6*count,6),generator=generator)
    def __len__(self):return len(self.labels)
    def __getitem__(self,index):return self.features[index],self.labels[index]
    def __getitems__(self,indices):return [self[i] for i in indices]
    def assert_unchanged(self):
        if self.changed:raise ValueError('Source changed')

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.bn=torch.nn.BatchNorm1d(256);self.drop=torch.nn.Dropout(.1);self.head=torch.nn.Linear(256,156)
    def forward(self,x):return self.head(self.drop(self.bn(x[:,0]))).reshape(-1,6,26)

def views(count=200):
    records=[dict(audio_path=f'{i}.wav',performer_id=f'{i:02d}',composition_id='same-composition',group_id='guitarset:same-composition',frames=count) for i in range(6)]
    protocol=build_folds(records,list(range(6)));packed=MemoryPacked(count)
    return packed,records,protocol,{s:PerformerDataset(packed,records,protocol,0,s) for s in ('train','val','test')}

class WeeklyTests(unittest.TestCase):
    def test_split_order_repeats_guard_and_metadata_change(self):
        packed,records,protocol,data=views(8)
        self.assertTrue(data['train'].group_ids & data['val'].group_ids)
        validate_performer_pair(data['train'],data['val'])
        request=[4,0,4,len(data['train'])-1]
        got=data['train'].__getitems__(request)
        for i,(f,y) in zip(request,got):
            expected=packed[data['train'].translate(i)]
            self.assertTrue(torch.equal(f,expected[0]));self.assertTrue(torch.equal(y,expected[1]))
        with self.assertRaises(IndexError):data['train'][-1]
        with self.assertRaises(ValueError):validate_performer_pair(data['train'],data['test'])
        limited=PerformerDataset(packed,records,protocol,0,'train',limit_frames=9)
        limited.assert_unchanged();self.assertEqual(len(limited),9)
        self.assertEqual(limited.selection,PerformerDataset(packed,records,protocol,0,'train',limit_frames=9).selection)
        packed.changed=True
        with self.assertRaisesRegex(ValueError,'Source'):data['train'].assert_unchanged()
        packed.changed=False;protocol['folds'][0]['parts']['train'].reverse()
        with self.assertRaisesRegex(ValueError,'protocol'):data['train'].assert_unchanged()
    def test_duplicate_components_excluded_from_all_boundary_parts(self):
        records=[]
        for i in range(6):
            for j in range(2):records.append(dict(audio_path=f'{i}-{j}',performer_id=f'{i:02d}',composition_id='piece',group_id='piece',frames=4))
        duplicate_ids=list(range(12));duplicate_ids[0]=duplicate_ids[2]='duplicate'
        protocol=build_folds(records,duplicate_ids)
        self.assertEqual(protocol['folds'][0]['excluded'],[0,2])
        all_ids=sum(protocol['folds'][0]['parts'].values(),[])
        self.assertNotIn(0,all_ids);self.assertNotIn(2,all_ids)
    def test_default_stays_strict_and_performer_resume_is_exact(self):
        packed,records,protocol,data=views()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def run(path,stop=None,policy=POLICY):
                torch.manual_seed(42);model=Tiny();optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
                return train_model(model,optimizer,data['train'],data['val'],num_epochs=5,batch_size=256,device='cpu',seed=42,
                                   checkpoint_dir=path,checkpoint_every_steps=1,should_stop=stop,split_policy=policy)
            with self.assertRaisesRegex(ValueError,'composition'):run(root/'strict',policy='composition')
            run(root/'continuous')
            calls=[0]
            def stop():calls[0]+=1;return calls[0]==1
            run(root/'resume',stop)
            partial=torch.load(root/'resume/last_checkpoint.pt',weights_only=True)
            self.assertEqual(partial['global_step'],1);self.assertEqual(partial['next_batch'],1)
            run(root/'resume')
            a=torch.load(root/'continuous/last_checkpoint.pt',weights_only=True);b=torch.load(root/'resume/last_checkpoint.pt',weights_only=True)
            for key in ('model_state_dict','optimizer_state_dict','history','rng_state','signature'):
                self.assertEqual(digest(a[key]),digest(b[key]),key)
            with patch('torch.optim.Adam.step',side_effect=AssertionError('Repeated step')):run(root/'resume')
            with self.assertRaisesRegex(ValueError,'Unknown split'):run(root/'bad',policy='unsafe')
    def test_budget_persistence_pause_expiry_and_performer_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            now=[0.];b=GPUBudget(Path(tmp)/'budget.json',limit_seconds=3,clock=lambda:now[0])
            b.active=True;now[0]=1;b.tick();self.assertEqual(b.used,1)
            now[0]=100;b.tick();self.assertEqual(b.used,3);self.assertTrue(b.expired())
            b.active=False;now[0]=200;b.tick();self.assertEqual(b.used,3)
            self.assertEqual(GPUBudget(b.path,limit_seconds=3).used,3)
            with self.assertRaises(ValueError):GPUBudget(b.path,limit_seconds=4)
            with self.assertRaises(InterruptedError):
                with b.measure():pass
        values={'a':[.1,.2,.3,.4,.5,.6],'b':[.05,.15,.25,.35,.45,.55]}
        result=performer_summary(values)
        self.assertEqual(len(result['draws']),1000)
        np.testing.assert_allclose(result['paired_differences_ci95']['a minus b'],[.05,.05])
        self.assertAlmostEqual(result['models']['a']['macro_performer_f1'],.35)
    def test_weekly_train_wrapper_stop_resume_and_completed_guard(self):
        from weekly_real_audio import Queue
        from train_utils import train_model as core
        packed,records,protocol,data=views()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with Monitor(root/'parent','fixture') as parent:
                q=Queue(dict(root=str(root),gpu_limit_hours=30,reserve_gib=100,protocol=POLICY),parent,'real_audio_fixture');q.identity=dict(code={},checkpoints={},source_manifests={})
                # Actual core training on CPU; only hardware and disk-reserve hooks are adapted for the fixture.
                def cpu_train(*a,**kw):kw['device']='cpu';return core(*a,**kw)
                with patch('weekly_real_audio.models.TabCNNBaseline',Tiny),patch.object(torch.nn.Module,'cuda',lambda s:s),\
                     patch('weekly_real_audio.torch.cuda.reset_peak_memory_stats'),patch('weekly_real_audio.torch.cuda.synchronize'),\
                     patch('weekly_real_audio.require_space'),patch('weekly_real_audio.project_event'),patch('weekly_real_audio.train_model',side_effect=cpu_train):
                    with Monitor(root/'model','fixture') as m:
                        q.train('TabCNNBaseline',data,[],root/'fold00/model',m,pilot=True,stop_first=True)
                    partial=torch.load(root/'fold00/model/last_checkpoint.pt',weights_only=True)
                    self.assertEqual(partial['global_step'],1)
                    with Monitor(root/'resumed','fixture') as m:r=q.train('TabCNNBaseline',data,[],root/'fold00/model',m,pilot=True)
                    before=(root/'fold00/model/last_checkpoint.pt').read_bytes()
                    with Monitor(root/'completed','fixture') as m,patch('torch.optim.Adam.step',side_effect=AssertionError('Repeated step')):
                        q.train('TabCNNBaseline',data,[],root/'fold00/model',m,pilot=True)
                    self.assertEqual(before,(root/'fold00/model/last_checkpoint.pt').read_bytes());self.assertTrue(r['complete'])
