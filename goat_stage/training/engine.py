"""Committed-batch state for the isolated GOAT loop (CPU-testable)."""
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from audio_utils import atomic_torch_save
from train_utils import ResumableBatchSampler
from .core import MaskedTabLoss


def rng_state(cuda):
    state=np.random.get_state()
    return dict(python=random.getstate(),numpy=[state[0],state[1].tolist(),*state[2:]],
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if cuda else [])


def restore_rng(state):
    random.setstate(state['python']); torch.set_rng_state(state['torch'])
    n=state['numpy']; np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),*n[2:]))
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])


def train_epochs(model,optimizer,data,*,identity,epochs,batch_size,seed,checkpoint,
                 forward=None,validate=None,stop=lambda:False,on_batch=None,on_epoch=None,
                 on_checkpoint=None,save_steps=1000,save_seconds=300):
    checkpoint=Path(checkpoint); device=next(model.parameters()).device
    criterion=MaskedTabLoss().to(device)
    state=dict(epoch=0,next_batch=0,global_step=0,history=[],best=None)
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['identity']!=identity: raise ValueError('GOAT exact-resume identity changed')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        state={k:saved[k] for k in state}; restore_rng(saved['rng'])
    last_saved=time.monotonic()

    def commit(best=False):
        nonlocal last_saved
        payload=dict(state,identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),
                     rng=rng_state(device.type=='cuda'))
        atomic_torch_save(payload,checkpoint)
        if best: atomic_torch_save(payload,checkpoint.with_name('best_checkpoint.pt'))
        last_saved=time.monotonic()
        if on_checkpoint: on_checkpoint(str(checkpoint),state['global_step'])

    if not checkpoint.exists(): commit()
    while state['epoch']<epochs:
        epoch=state['epoch']; start=state['next_batch']
        sampler=ResumableBatchSampler(len(data),batch_size,seed,epoch,start)
        loader=DataLoader(data,batch_sampler=sampler,num_workers=0,
                          generator=torch.Generator().manual_seed(seed+10000+epoch))
        model.train()
        for batch_index,batch in enumerate(loader,start=start):
            batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits=forward(model,batch) if forward else model(batch['features'])
            loss=criterion(logits,batch['labels'],batch['mask'])
            if batch['mask'].any():
                loss.backward(); optimizer.step(); state['global_step']+=1
            state['next_batch']=batch_index+1
            if on_batch: on_batch(dict(state,loss=float(loss.detach()),batch=batch_index))
            stopping=stop()
            if stopping or (state['global_step'] and state['global_step']%save_steps==0) or time.monotonic()-last_saved>=save_seconds:
                commit()
            if stopping: return dict(state,stopped=True)
        model.eval()
        metrics=validate(model) if validate else {'score':0.}
        score=metrics['score']
        if score is None or not math.isfinite(score): raise ValueError('No finite validated selection score')
        improved=state['best'] is None or score>state['best']
        if improved: state['best']=score
        state['history'].append(dict(epoch=epoch+1,metrics=metrics,global_step=state['global_step']))
        state.update(epoch=epoch+1,next_batch=0)
        commit(best=improved)
        if on_epoch: on_epoch(state['history'][-1])
        if stop(): return dict(state,stopped=True)
    return dict(state,stopped=False)
