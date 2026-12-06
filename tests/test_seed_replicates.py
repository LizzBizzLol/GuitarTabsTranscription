import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import torch
import test_infrastructure as fixtures
from benchmark_workflow import digest
from dev_pilot import FrameSelection
from dev_seed_replicates import run_model, ORDER, SEEDS
from process_monitor import Monitor


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.bn=torch.nn.BatchNorm1d(256);self.head=torch.nn.Linear(256,156)
    def forward(self,x):
        return self.head(self.bn(x[:,0])).reshape(-1,6,26)


class SeedReplicateTests(TestCase):
    def test_seed_resume_completed_and_changed_settings(self):
        f=fixtures.Acceptance();f.setUp()
        try:
            train,val=f.data()
            data=dict(train=FrameSelection(train,[0,2,2,5]*75),val=FrameSelection(val,[0,2,3,4]))
            config=dict(root=str(f.root),device='cpu',reserve_gib=0)
            with patch('dev_seed_replicates.models.TabCNNBaseline',Tiny),patch('dev_seed_replicates.project_event'):
                for seed in SEEDS:
                    a=f.root/f'a{seed}';b=f.root/f'b{seed}'
                    with Monitor(f.root/f'ma{seed}','test') as m:
                        run_model(config,data,[],a,'TabCNNBaseline',seed,m)
                    count=[0]
                    with Monitor(f.root/f'mb{seed}','test') as m:
                        def stop():
                            count[0]+=1;return count[0]==1
                        m.stopping=stop
                        with self.assertRaises(InterruptedError):run_model(config,data,[],b,'TabCNNBaseline',seed,m)
                    partial=torch.load(b/'last_checkpoint.pt',weights_only=True)
                    self.assertEqual((partial['global_step'],partial['next_batch']),(1,1))
                    with Monitor(f.root/f'mc{seed}','test') as m:
                        run_model(config,data,[],b,'TabCNNBaseline',seed,m)
                    sa=torch.load(a/'last_checkpoint.pt',weights_only=True);sb=torch.load(b/'last_checkpoint.pt',weights_only=True)
                    for key in ('model_state_dict','optimizer_state_dict','history','rng_state'):
                        self.assertEqual(digest(sa[key]),digest(sb[key]),key)
                    with Monitor(f.root/f'md{seed}','test') as m,patch('torch.optim.Adam.step',side_effect=AssertionError('repeated step')):
                        run_model(config,data,[],b,'TabCNNBaseline',seed,m)
                    with Monitor(f.root/f'me{seed}','test') as m:
                        with self.assertRaisesRegex(ValueError,'Initial weights'):
                            run_model(config,data,[],b,'TabCNNBaseline',seed+10,m)
                self.assertNotEqual(digest(torch.load(f.root/'a43'/'initial_weights.pt',weights_only=True)),
                                    digest(torch.load(f.root/'a44'/'initial_weights.pt',weights_only=True)))
        finally:f.tearDown()

    def test_registered_order_and_seeds(self):
        self.assertEqual(len(ORDER),6);self.assertEqual(len(set(ORDER)),6);self.assertEqual(SEEDS,(43,44))
