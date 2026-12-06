"""Registered WSL base/head fitting; Val only, never model Test evaluation."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch

from audio_utils import _atomic_write
from .artifact_io import atomic_json_save
import models
from .core import FrameRecords,SequenceBlocks,TemporalHead,active_metrics,adamw_groups,base_forward,head_forward
from .engine import train_epochs
from .official_backend import reference_mamba_class


def local(path):
    return '/mnt/'+path[0].lower()+'/'+path[3:].replace('\\','/') if len(path)>2 and path[1]==':' else path


def read(path): return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def tensor_digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def seed_all(seed):
    torch.set_num_threads(2); random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False


def finite_tree(value):
    if isinstance(value,torch.Tensor) and not torch.isfinite(value).all(): raise ValueError('Nonfinite checkpoint tensor')
    if isinstance(value,dict):
        for child in value.values(): finite_tree(child)
    elif isinstance(value,(list,tuple)):
        for child in value: finite_tree(child)


def run(out,request_path,backend):
    import psutil
    from torch.utils.data import DataLoader
    request=read(request_path)
    if request['backend']!=backend: raise ValueError('Requested backend differs')
    base=request['kind']=='base'
    if request['kind'] not in ('base','mamba','pointwise'): raise ValueError('Unregistered training kind')
    if request['model'] not in ('TabCNNBaseline','FullFrequencyUNet','TruncatedFrequencyUNet'): raise ValueError('Unregistered backbone')
    if base and (request['seed']!=42 or request['epochs']!=5 or request['lr']!=.0003 or request['wd']!=0):
        raise ValueError('Base protocol changed')
    if not base and (request['seed'] not in (42,43,44) or request['epochs']!=10 or
                     request['lr'] not in (.0001,.0003,.001) or request['wd'] not in (0,.0001)):
        raise ValueError('Head protocol changed')
    manifest_path=Path(local(request['manifest']))
    if digest(manifest_path)!=request['manifest_sha256']: raise ValueError('Training cache registry changed')
    source=read(manifest_path)
    records=[{k:local(v) if k in ('features','labels','mask') else v for k,v in r.items()}
             for r in source['records'] if r['split'] in ('train','val')]
    for r in records:
        for key in ('features','labels','mask'):
            if digest(r[key])!=r[key+'_sha256']: raise ValueError('Input cache changed before training/resume')
    make=lambda role:[r for r in records if r['split']==role]
    window=request.get('window',65)
    if not base and window not in (1,33,65,129,257): raise ValueError('Unregistered context')
    train=FrameRecords(make('train'),mmap_limit=2**30) if base else SequenceBlocks(make('train'),window,mmap_limit=2**30)
    val=FrameRecords(make('val'),mmap_limit=2**30) if base else SequenceBlocks(make('val'),window,mmap_limit=2**30)
    batch_size=256 if base else 16
    seed_all(request['seed'])
    if base: model=getattr(models,request['model'])()
    else:
        from mamba_ssm.modules.mamba_simple import Mamba
        if backend=='official_reference_graphs':
            from .graph_backend import graph_mamba_class
            cls=graph_mamba_class()
        elif backend=='official_reference_views':
            from .view_backend import view_mamba_class
            cls=view_mamba_class()
        else: cls=reference_mamba_class() if backend=='official_reference' else Mamba
        model=TemporalHead(request['feature_dim'],mamba=request['kind']=='mamba',mamba_class=cls)
    initial=dict(seed=request['seed'],fresh_weights_sha256=tensor_digest(model),request=request)
    if (out/'initialization.json').exists():
        if read(out/'initialization.json')!=initial: raise ValueError('Fresh initialization changed')
    else: atomic_json_save(initial,out/'initialization.json')
    model.cuda(); torch.cuda.reset_peak_memory_stats()
    optimizer=(torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=0) if base else
               torch.optim.AdamW(adamw_groups(model,request['wd']),lr=request['lr']))
    forward=base_forward if base else lambda model,batch:head_forward(model,batch,window)
    identity=dict(request=request,manifest_sha256=digest(manifest_path),torch=str(torch.__version__),cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(0),backend=backend,
                  engine_sha256=digest(Path(__file__).with_name('engine.py')),core_sha256=digest(Path(__file__).with_name('core.py')))
    peak_ram=[0]; started=time.monotonic()

    def guard():
        ram=psutil.Process().memory_info().rss; peak_ram[0]=max(peak_ram[0],ram)
        if ram>6*2**30: raise MemoryError('GOAT worker exceeds RAM6GiB')
        disk=os.statvfs(out)
        if disk.f_bavail*disk.f_frsize<100*2**30: raise OSError('GOAT disk reserve below100GiB')

    def progress(**fields):
        guard()
        atomic_json_save(dict(heartbeat=time.time(),model=request['model'],kind=request['kind'],
            ram_bytes=psutil.Process().memory_info().rss,gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            mapped_bytes=train.mapped+val.mapped,**fields),out/'progress.json')

    def validate(model):
        counts=[torch.zeros(6,26,26,dtype=torch.int64) for _ in val.records]
        done=0
        with torch.no_grad():
            for batch in DataLoader(val,batch_size=batch_size,num_workers=0,generator=torch.Generator().manual_seed(42000)):
                if (out/'stop.request').exists(): raise InterruptedError('Stop during Val; last committed training cursor retained')
                cuda=dict(batch,features=batch['features'].cuda())
                logits=forward(model,cuda)
                if not torch.isfinite(logits).all(): raise ValueError('Nonfinite Val logits')
                prediction=logits.argmax(-1).cpu()
                record_ids=batch['record'] if base else batch['item']
                for ri in record_ids.unique().tolist():
                    selected=record_ids==ri
                    y,m,p=batch['labels'][selected],batch['mask'][selected],prediction[selected]
                    for s in range(6):
                        ids=y[...,s][m[...,s]]*26+p[...,s][m[...,s]]
                        counts[ri][s]+=torch.bincount(ids,minlength=26*26).reshape(26,26)
                done+=len(record_ids)
                progress(phase='Validation',completed=done,total=len(val),unit='frames' if base else 'blocks')
        by_item=defaultdict(list); versions=[]
        for record,c in zip(val.records,counts):
            metric=active_metrics(c)
            if metric['active_f1'] is None: raise ValueError('No active Val metric')
            by_item[record['item']].append(metric['active_f1'])
            versions.append(dict(item=record['item'],version=record['version'],metrics=metric))
        if any(len(v)!=6 for v in by_item.values()): raise ValueError('Incomplete Val item audio versions')
        pooled=sum(counts)
        return dict(score=float(np.mean([np.mean(v) for v in by_item.values()])),
                    macro_item_active_f1=float(np.mean([np.mean(v) for v in by_item.values()])),
                    pooled=active_metrics(pooled),per_string=[active_metrics(c.unsqueeze(0)) for c in pooled],
                    versions=versions,confusion=pooled.tolist())

    def batch(state):
        progress(phase='Training',epoch=state['epoch']+1,completed=state['epoch']*len(train)+min(state['next_batch']*batch_size,len(train)),
                 total=request['epochs']*len(train),unit='frames' if base else 'blocks',loss=state['loss'],global_step=state['global_step'])
        with (out/'step_loss.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(step=state['global_step'],epoch=state['epoch']+1,batch=state['next_batch'],loss=state['loss']))+'\n')

    def checkpoint(path,step): progress(phase='Checkpoint committed',checkpoint=path,global_step=step,last_checkpoint_at=time.time())
    step_path=out/'step_loss.jsonl'
    if step_path.exists():
        if not (out/'last_checkpoint.pt').exists(): raise ValueError('Step history exists without a committed checkpoint')
        cursor=torch.load(out/'last_checkpoint.pt',map_location='cpu',weights_only=True)
        data=step_path.read_bytes(); retained=[]
        for index,line in enumerate(data.splitlines()):
            try: row=json.loads(line)
            except ValueError:
                if index!=len(data.splitlines())-1: raise
                continue
            if row['epoch']<=cursor['epoch'] or row['epoch']==cursor['epoch']+1 and row['batch']<=cursor['next_batch']:
                retained.append(line)
        prefix=b''.join(line+b'\n' for line in retained)
        if prefix!=data:
            _atomic_write(out/f'step_loss_archive_{time.time_ns()}.jsonl',lambda stream:stream.write(data))
            _atomic_write(step_path,lambda stream:stream.write(prefix))
    try:
        if (out/'stop.request').exists(): raise InterruptedError('Stop before the next training batch')
        state=train_epochs(model,optimizer,train,identity=identity,epochs=request['epochs'],batch_size=batch_size,
            seed=request['seed'],checkpoint=out/'last_checkpoint.pt',forward=forward,validate=validate,
            stop=lambda:(out/'stop.request').exists(),on_batch=batch,on_checkpoint=checkpoint)
    finally: train.close(); val.close()
    if state['stopped']: raise InterruptedError('GOAT training stopped with committed checkpoint')
    paths={kind:out/(kind+'_checkpoint.pt') for kind in ('last','best')}
    for kind,path in paths.items():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['identity']!=identity: raise ValueError('Checkpoint identity differs')
        finite_tree(saved['model']); finite_tree(saved['optimizer'])
        if kind=='last' and (saved['epoch']!=request['epochs'] or saved['next_batch']!=0 or len(saved['history'])!=request['epochs']):
            raise ValueError('Training did not complete every registered epoch')
    atomic_json_save(dict(complete=True,request=request,initialization=initial,
                         best_val_macro_item_active_f1=state['best'],history=state['history'],global_step=state['global_step'],
                         last_sha256=digest(paths['last']),best_sha256=digest(paths['best']),
                         ram_peak_bytes=peak_ram[0],vram_peak_bytes=torch.cuda.max_memory_allocated(),
                         elapsed_seconds=time.monotonic()-started,test_evaluated=False),out/'report.json')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--request',required=True)
    p.add_argument('--backend',choices=('official_fused','official_reference','official_reference_views','official_reference_graphs'),required=True); args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    atomic_json_save(dict(pid=os.getpid(),module='goat_stage.training.gpu_worker',output=str(out)),out/'worker_identity.json')
    run(out,args.request,args.backend)


if __name__=='__main__': main()
