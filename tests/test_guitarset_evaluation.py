from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from audio_utils import atomic_json_save, file_identity
from packed_dataset import sha256
from guitarset_evaluation import (add_confusion, metrics, bootstrap_counts, aggregate_tracks,
    evaluate_variant, load_receipt, save_receipt, verified_sources)
from workflow_lock import workflow_lease


class Probe:
    def __init__(self,stop_after=None):self.done=0;self.stop_after=stop_after
    def update(self,**kw):self.done=kw.get('completed',self.done)
    def stopping(self):return self.stop_after is not None and self.done>=self.stop_after
    def event(self,*args,**kw):pass


class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.bn=nn.BatchNorm1d(1);self.drop=nn.Dropout(.25);self.bias=nn.Parameter(torch.randn(6,26));self.calls=0
    def forward(self,x):
        self.calls+=1
        return self.drop(self.bn(x)).mean((1,2))[:,None,None]+self.bias


class Data:
    def __init__(self):
        self.arrays=[(torch.randn(7,256),torch.randint(0,26,(7,6))) for _ in range(3)];self.loads=[]
    def _load_track(self,i):self.loads.append(i);return self.arrays[i]
    def assert_unchanged(self):pass


class EvaluationTests(unittest.TestCase):
    def test_metrics_exact_errors_and_silence(self):
        y=torch.full((2,6),25);p=y.clone();y[0,0]=3;p[0,0]=3;y[0,1]=4;p[1,0]=2;y[1,1]=7;p[1,1]=8
        c=torch.zeros(6,26,26,dtype=torch.long);add_confusion(c,y,p);m=metrics(c,4.,2)
        a=m['aggregate'];self.assertEqual((a['tp'],a['missed_note'],a['false_note'],a['wrong_fret']),(1,1,1,1))
        self.assertAlmostEqual(a['active_f1'],1/3);self.assertEqual(m['loss'],2.)
        empty=torch.zeros_like(c);add_confusion(empty,y,torch.full_like(y,25))
        self.assertEqual(metrics(empty,0.,2)['aggregate']['active_f1'],0.)

    def test_resume_rows_equivalence_modes_rng_bn_no_optimizer(self):
        torch.manual_seed(42);data=Data();model=Tiny();model.bn.eval()
        initial={k:v.clone() for k,v in model.state_dict().items()};rng=torch.get_rng_state().clone()
        records=[dict(frames=7,audio_path=str(i),performer_id=f'{i:02d}',composition_id='a' if i<2 else 'b',performance_style='solo') for i in range(3)]
        groups=['a','b'];draws=np.random.default_rng(42).integers(0,2,(1000,2))
        with tempfile.TemporaryDirectory() as tmp,patch('torch.optim.Adam',side_effect=AssertionError('No optimizer allowed')):
            root=Path(tmp)
            full=evaluate_variant(model,data,records,root/'full','one',Probe(),groups,draws,device='cpu')
            self.assertTrue(model.training);self.assertFalse(model.bn.training)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in initial.items()))
            with self.assertRaises(InterruptedError):
                evaluate_variant(model,data,records,root/'resume','one',Probe(7),groups,draws,device='cpu')
            self.assertTrue((root/'resume'/'tracks'/'0000.json').exists())
            self.assertFalse((root/'resume'/'tracks'/'0001.json').exists())
            data.loads.clear();res=evaluate_variant(model,data,records,root/'resume','one',Probe(),groups,draws,device='cpu')
            self.assertEqual(data.loads,[1,2]);self.assertEqual(full['confusion'],res['confusion'])
            self.assertEqual(full['loss'],res['loss']);self.assertEqual(full['active_f1_ci95'],res['active_f1_ci95'])
            before=model.calls;evaluate_variant(model,data,records,root/'resume','one',Probe(),groups,draws,device='cpu')
            self.assertEqual(before,model.calls)
            with self.assertRaises(ValueError):
                evaluate_variant(model,data,records,root/'resume','other-model',Probe(),groups,draws,device='cpu')
            c=records[0].copy();c['frames']=8
            with self.assertRaises(ValueError):
                evaluate_variant(model,data,[c]+records[1:],root/'resume','one',Probe(),groups,draws,device='cpu')

    def test_bootstrap_cluster_determinism(self):
        draws=np.random.default_rng(42).integers(0,1,(1000,1))
        self.assertEqual(bootstrap_counts([[1,2,2]],draws),[1/3,1/3])
        self.assertEqual(bootstrap_counts([[0,0,0]],draws),[0.,0.])

    def test_corruption_sources_and_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);paths={}
            for kind in ('audio','annotation','features','labels'):
                p=root/kind;p.write_text(kind);paths[kind]=p
            row=dict(audio_path=str(paths['audio']),annotation_path=str(paths['annotation']),
                     signature={k:file_identity(paths[k]) for k in ('audio','annotation')},
                     **{k:dict(path=str(paths[k]),sha256=sha256(paths[k])) for k in ('features','labels')})
            baseline=root/'research'/'research_20261015_v4';baseline.mkdir(parents=True)
            atomic_json_save(dict(inputs={str(paths[k]):sha256(paths[k]) for k in ('audio','annotation')}),baseline/'identity.json')
            manifest={'records':[row]};verified_sources(root,manifest,Probe())
            paths['features'].write_text('corrupt')
            with self.assertRaises(ValueError):verified_sources(root,manifest,Probe())
            p=root/'receipt.json';save_receipt(p,'one',{'a':1});atomic_json_save({'identity':'one','value':{'a':2},'sha256':'wrong'},p)
            with self.assertRaises(ValueError):load_receipt(p,'one')
            with workflow_lease(root,'dev_lr_trial'):
                with self.assertRaises(ValueError):
                    with workflow_lease(root,'guitarset_evaluate'):self.fail('No concurrent GPU lease')


if __name__=='__main__':unittest.main()
