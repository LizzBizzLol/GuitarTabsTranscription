import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
import models
from train_utils import GuitarTabLoss
from goat_stage.training.core import FrozenFeatures,MaskedTabLoss,SequenceBlocks,TemporalHead,adamw_groups,base_forward,confusion


class CoreTests(unittest.TestCase):
    def test_all_known_loss_equals_previous_contract(self):
        torch.manual_seed(42); x=torch.randn(7,6,26); y=torch.randint(0,26,(7,6))
        self.assertTrue(torch.equal(MaskedTabLoss()(x,y,torch.ones_like(y,dtype=torch.bool)),GuitarTabLoss()(x,y)))

    def test_unknown_labels_have_zero_gradient(self):
        x=torch.randn(3,6,26,requires_grad=True); y=torch.zeros(3,6,dtype=torch.long)
        mask=torch.ones_like(y,dtype=torch.bool); mask[:,2]=False; y[:,2]=255
        MaskedTabLoss()(x,y,mask).backward()
        self.assertEqual(x.grad[:,2].abs().sum(),0)
        self.assertGreater(x.grad[:,0].abs().sum(),0)
        self.assertEqual(confusion(x,y,mask)[2].sum(),0)

    def test_all_masked_loss_finite_zero(self):
        x=torch.randn(2,6,26,requires_grad=True); y=torch.full((2,6),255,dtype=torch.long)
        loss=MaskedTabLoss()(x,y,torch.zeros_like(y,dtype=torch.bool)); loss.backward()
        self.assertEqual(loss,0); self.assertEqual(x.grad.abs().sum(),0)

    def test_historical_string_order_converted_to_gp_order(self):
        class Ordered(nn.Module):
            def forward(self,x):
                return torch.nn.functional.one_hot(torch.arange(6),26).float().expand(len(x),6,26)
        prediction=base_forward(Ordered(),{'features':torch.zeros(2,256)}).argmax(-1)
        self.assertEqual(prediction[0].tolist(),[5,4,3,2,1,0])

    def test_blocks_cover_each_target_once_and_pad_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            records=[]
            for item,n in enumerate((20,3)):
                row=dict(frames=n)
                for key,value in [('features',np.arange(n,dtype=np.float32)[:,None]+100*item),
                                  ('labels',np.zeros((n,6),dtype=np.uint8)),('mask',np.ones((n,6),dtype=bool))]:
                    p=Path(tmp)/f'{item}_{key}.npy'; np.save(p,value); row[key]=str(p)
                records.append(row)
            data=SequenceBlocks(records,window=33)
            self.assertEqual(len(data),3)
            for item,n in enumerate((20,3)):
                ids=[]
                for i in range(len(data)):
                    block=data[i]
                    if block['item']!=item: continue
                    ids.extend(block['target_ids'][block['target_ids']>=0].tolist())
                    self.assertTrue(((block['features']>=100*item)&(block['features']<100*item+n)).all())
                    self.assertFalse(block['mask'][block['target_ids']<0].any())
                self.assertEqual(ids,list(range(n)))
            data.close()

    def test_frozen_features_no_weight_or_bn_change(self):
        torch.set_num_threads(1)
        for name,width in [('TabCNNBaseline',1024),('FullFrequencyUNet',256),('TruncatedFrequencyUNet',1792)]:
            model=getattr(models,name)(); frozen=FrozenFeatures(model,name)
            initial={k:v.clone() for k,v in model.state_dict().items()}
            frozen.train(True)
            x=torch.randn(2,1,256); result=frozen(x)
            self.assertTrue(torch.equal(result,frozen(x)))
            self.assertEqual(result.shape,(2,width)); self.assertFalse(result.requires_grad)
            self.assertFalse(any(m.training for m in model.modules()))
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertTrue(all(torch.equal(v,initial[k]) for k,v in model.state_dict().items()))

    def test_t1_does_not_carry_state_between_targets(self):
        class MockMamba(nn.Module):
            def __init__(self,**kwargs): super().__init__()
            def forward(self,x): return x.cumsum(1)
        head=TemporalHead(4,mamba=True,mamba_class=MockMamba,dropout=0).eval()
        x=torch.randn(2,17,4)
        independent=head(x,independent=True)
        changed=x.clone(); changed[:,0]+=100
        perturbed=head(changed,independent=True)
        self.assertTrue(torch.equal(independent[:,1:],perturbed[:,1:]))
        self.assertFalse(torch.equal(independent[:,0],perturbed[:,0]))

    def test_official_decay_exempt_flag_respected(self):
        model=nn.Linear(3,4); model.bias._no_weight_decay=True
        groups=adamw_groups(model,.001)
        self.assertIs(groups[1]['params'][0],model.bias)
        self.assertEqual(groups[1]['weight_decay'],0)


if __name__=='__main__': unittest.main()
