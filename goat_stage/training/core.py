"""Isolated masked learning contracts; existing model APIs are unchanged."""
from bisect import bisect_right
from collections import OrderedDict
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


class MaskedTabLoss(nn.Module):
    def __init__(self,silence_weight=.1):
        super().__init__()
        weights=torch.ones(26); weights[25]=silence_weight
        self.register_buffer('weights',weights)

    def forward(self,logits,targets,mask):
        if logits.shape[:-1]!=targets.shape or targets.shape!=mask.shape or targets.shape[-1]!=6:
            raise ValueError('Expected logits [...,6,26], matching labels and string mask')
        if logits.shape[-1]!=26 or targets.dtype!=torch.long or mask.dtype!=torch.bool:
            raise ValueError('Invalid masked learning dtype/classes')
        if not torch.isfinite(logits).all(): raise ValueError('Nonfinite logits')
        if mask.any() and ((targets[mask]<0)|(targets[mask]>25)).any():
            raise ValueError('Known labels outside 0..25')
        safe=targets.masked_fill(~mask,25)
        flat=logits.reshape(-1,6,26); safe=safe.reshape(-1,6); mask=mask.reshape(-1,6)
        loss=logits.sum()*0
        for s in range(6):
            if mask[:,s].any():
                loss=loss+F.cross_entropy(flat[mask[:,s],s],safe[mask[:,s],s],weight=self.weights,reduction='none').mean()
        return loss


def confusion(logits,labels,mask):
    predictions=logits.argmax(-1)
    counts=torch.zeros(6,26,26,dtype=torch.int64,device=logits.device)
    for s in range(6):
        selected=mask[...,s]
        index=labels[...,s][selected]*26+predictions[...,s][selected]
        counts[s]=torch.bincount(index,minlength=26*26).reshape(26,26)
    return counts


def active_metrics(counts):
    counts=counts.to(torch.float64)
    tp=counts.diagonal(dim1=-2,dim2=-1)[...,:25].sum()
    fp=counts[...,:,:25].sum()-tp
    fn=counts[...,:25,:].sum()-tp
    denom=2*tp+fp+fn
    return dict(active_f1=float(2*tp/denom) if denom else None,
                tp=int(tp),fp=int(fp),fn=int(fn),verified=int(counts.sum()))


class SequenceBlocks(Dataset):
    """Central17 targets, edge repetition, no cross-item context or target repeats.

    For T=1, features contain the17 independent target frames; the head's
    independent=True mode resets state separately for each of them.
    """
    def __init__(self,records,window=65,core=17,mmap_limit=2*2**30):
        if window!=1 and (window<core or (window-core)%2): raise ValueError('Invalid centered context')
        self.records=records; self.window=window; self.core=core
        self.ends=[]; total=0
        for r in records:
            total+=math.ceil(r['frames']/core); self.ends.append(total)
        self.cache=OrderedDict(); self.mapped=0; self.limit=mmap_limit

    def __len__(self): return self.ends[-1] if self.ends else 0

    def close(self):
        for values in self.cache.values():
            for value in values: value._mmap.close()
        self.cache.clear(); self.mapped=0

    def arrays(self,index):
        if index in self.cache:
            self.cache.move_to_end(index); return self.cache[index]
        r=self.records[index]
        values=tuple(np.load(r[k],mmap_mode='r',allow_pickle=False) for k in ('features','labels','mask'))
        if not (len(values[0])==len(values[1])==len(values[2])==r['frames']): raise ValueError('Cache frame mismatch')
        size=sum(a.nbytes for a in values)
        if size>self.limit: raise MemoryError('Single sequence cache exceeds mmap limit')
        while self.cache and self.mapped+size>self.limit:
            _,old=self.cache.popitem(last=False)
            self.mapped-=sum(a.nbytes for a in old)
            for a in old: a._mmap.close()
        self.cache[index]=values; self.mapped+=size
        return values

    def __getitem__(self,index):
        if index<0 or index>=len(self): raise IndexError(index)
        item=bisect_right(self.ends,index)
        block=index-(self.ends[item-1] if item else 0)
        features,labels,mask=self.arrays(item)
        start=block*self.core; n=len(features)
        target_ids=np.arange(start,start+self.core)
        actual=target_ids<n
        clipped=target_ids.clip(0,n-1)
        if self.window==1:
            context=clipped
        else:
            left=(self.window-self.core)//2
            context=np.arange(start-left,start-left+self.window).clip(0,n-1)
        return dict(features=torch.from_numpy(np.array(features[context],copy=True)),
                    labels=torch.from_numpy(np.array(labels[clipped],dtype=np.int64,copy=True)),
                    mask=torch.from_numpy(np.array(mask[clipped]&actual[:,None],copy=True)),
                    target_ids=torch.from_numpy(np.where(actual,target_ids,-1)),item=item)


class FrozenFeatures(nn.Module):
    def __init__(self,backbone,name):
        super().__init__(); self.backbone=backbone; self.name=name
        for p in backbone.parameters(): p.requires_grad_(False)
        self.train(False)

    def train(self,mode=True):
        super().train(False); self.backbone.eval(); return self

    @torch.no_grad()
    def forward(self,x):
        self.backbone.eval()
        model=self.backbone
        if self.name=='TabCNNBaseline':
            for block in model.encoder: x=block(x)
            return F.adaptive_avg_pool1d(x,8).flatten(1)
        x,skips=model._encode(x)
        if self.name=='FullFrequencyUNet':
            for up,block,skip in zip(model.upsamples,model.decoder,reversed(skips)):
                x=block(torch.cat((up(x),skip),1))
            return F.adaptive_avg_pool1d(x,8).flatten(1)
        if self.name=='TruncatedFrequencyUNet':
            return torch.cat([pool(skip).flatten(1) for pool,skip in zip(model.feature_pools,skips)],1)
        raise ValueError('Unknown registered backbone')


class FrameRecords(SequenceBlocks):
    def __init__(self,records,mmap_limit=2*2**30):
        super().__init__(records,window=1,core=1,mmap_limit=mmap_limit)

    def __getitem__(self,index):
        if index<0 or index>=len(self): raise IndexError(index)
        item=bisect_right(self.ends,index)
        frame=index-(self.ends[item-1] if item else 0)
        features,labels,mask=self.arrays(item)
        return dict(features=torch.from_numpy(np.array(features[frame],copy=True)),
                    labels=torch.from_numpy(np.array(labels[frame],dtype=np.int64,copy=True)),
                    mask=torch.from_numpy(np.array(mask[frame],copy=True)),record=item)


def base_forward(model,batch):
    # Historical models declare output order 6..1; GOAT targets are explicitly 1..6.
    return model(batch['features'].unsqueeze(1)).flip(1)


def head_forward(model,batch,window=65,core=17):
    logits=model(batch['features'],independent=window==1)
    if window==1: return logits
    left=(window-core)//2
    return logits[:,left:left+core]


class TemporalHead(nn.Module):
    def __init__(self,features,*,mamba=False,mamba_class=None,dropout=.1):
        super().__init__()
        self.adapter=nn.Sequential(nn.Linear(features,128),nn.LayerNorm(128))
        self.hybrid=mamba
        self.dropout=nn.Dropout(dropout)
        if mamba:
            if mamba_class is None:
                from mamba_ssm.modules.mamba_simple import Mamba
                mamba_class=Mamba
            self.forward_blocks=nn.ModuleList([mamba_class(d_model=128,d_state=16,d_conv=4,expand=2) for _ in range(2)])
            self.reverse_blocks=nn.ModuleList([mamba_class(d_model=128,d_state=16,d_conv=4,expand=2) for _ in range(2)])
            self.forward_norms=nn.ModuleList([nn.LayerNorm(128) for _ in range(2)])
            self.reverse_norms=nn.ModuleList([nn.LayerNorm(128) for _ in range(2)])
        self.heads=nn.ModuleList([nn.Linear(256 if mamba else 128,26) for _ in range(6)])

    def forward(self,x,*,independent=False):
        shape=x.shape[:2]
        if independent: x=x.reshape(-1,1,x.shape[-1])
        x=self.adapter(x)
        if self.hybrid:
            forward,reverse=x,x.flip(1)
            for layer,norm in zip(self.forward_blocks,self.forward_norms):
                forward=forward+self.dropout(layer(norm(forward)))
            for layer,norm in zip(self.reverse_blocks,self.reverse_norms):
                reverse=reverse+self.dropout(layer(norm(reverse)))
            x=torch.cat((forward,reverse.flip(1)),dim=-1)
        else: x=self.dropout(x)
        out=torch.stack([head(x) for head in self.heads],dim=-2)
        return out.reshape(*shape,6,26) if independent else out


def adamw_groups(model,weight_decay):
    decay=[]; exempt=[]
    for p in model.parameters():
        if p.requires_grad: (exempt if getattr(p,'_no_weight_decay',False) else decay).append(p)
    return [dict(params=decay,weight_decay=weight_decay),dict(params=exempt,weight_decay=0.)]
