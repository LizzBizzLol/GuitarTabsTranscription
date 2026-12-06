from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn
from torch.utils.data import Dataset
from goat_stage.training.engine import train_epochs


class Fixture(Dataset):
    def __len__(self): return 19
    def __getitem__(self,i):
        return dict(features=torch.tensor([i/19.,1.,-1.]),labels=torch.full((6,),i%25,dtype=torch.long),
                    mask=torch.tensor([True,False,True,True,True,True]))


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(3,32),nn.Dropout(.1),nn.Linear(32,156))
    def forward(self,x): return self.net(x).reshape(-1,6,26)


class ResumeTests(unittest.TestCase):
    def test_committed_batch_resume_matches_uninterrupted(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            def fresh():
                torch.manual_seed(42); model=SmallModel(); return model,torch.optim.Adam(model.parameters(),lr=.0003)
            a,oa=fresh()
            options=dict(data=Fixture(),identity={'code':'fixture','data':'fixture','backend':'cpu'},
                         epochs=2,batch_size=4,seed=42)
            full=train_epochs(a,oa,checkpoint=Path(tmp)/'full.pt',**options)
            b,ob=fresh(); calls=[0]
            def stop(): calls[0]+=1; return calls[0]>=2
            interrupted=train_epochs(b,ob,checkpoint=Path(tmp)/'resume.pt',stop=stop,**options)
            self.assertTrue(interrupted['stopped']); self.assertEqual(interrupted['next_batch'],2)
            c,oc=fresh()
            resumed=train_epochs(c,oc,checkpoint=Path(tmp)/'resume.pt',**options)
            self.assertEqual(full,resumed)
            self.assertTrue(all(torch.equal(v,c.state_dict()[k]) for k,v in a.state_dict().items()))
            for k,v in oa.state_dict()['state'].items():
                for name,value in v.items():
                    self.assertTrue(torch.equal(value,oc.state_dict()['state'][k][name]))
            with self.assertRaisesRegex(ValueError,'identity changed'):
                train_epochs(c,oc,checkpoint=Path(tmp)/'resume.pt',**dict(options,identity={'different':True}))


if __name__=='__main__': unittest.main()
