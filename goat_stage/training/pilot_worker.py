"""WSL GPU throughput/resource pilot. Fresh disposable weights, no Test scoring."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import hashlib
import math
from pathlib import Path
import time
import numpy as np
import torch

from audio_utils import atomic_json_save
import models
from goat_stage.training.core import FrameRecords,MaskedTabLoss,TemporalHead,adamw_groups,base_forward
from goat_stage.training.engine import train_epochs


def local(path):
    return '/mnt/'+path[0].lower()+'/'+path[3:].replace('\\','/') if len(path)>2 and path[1]==':' else path


def read(path):
    import json
    return json.loads(Path(path).read_text())


def setup(seed=42):
    torch.set_num_threads(2); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def run(folder,manifest,backend):
    import psutil
    from torch.utils.data import DataLoader
    from train_utils import ResumableBatchSampler
    from goat_stage.training.official_backend import reference_mamba_class
    from mamba_ssm.modules.mamba_simple import Mamba
    mamba_class=reference_mamba_class() if backend=='official_reference' else Mamba
    rows=[]
    for r in read(manifest)['records']:
        if r['split']!='test':
            rows.append({k:local(v) if k in ('features','labels','mask') else v for k,v in r.items()})
    train=FrameRecords([r for r in rows if r['split']=='train'])
    val=FrameRecords([r for r in rows if r['split']=='val'])
    criterion=MaskedTabLoss().cuda()
    results=read(folder/'progress.json')['results'] if (folder/'progress.json').exists() else []
    def guard():
        if psutil.Process().memory_info().rss>6*2**30: raise MemoryError('Pilot RAM exceeds6GiB')
        if (folder/'stop.request').exists(): raise InterruptedError('Pilot stopped; receipts retained')
        if os.statvfs(folder).f_bavail*os.statvfs(folder).f_frsize<100*2**30: raise OSError('Disk reserve below100GiB')
    def saved(result):
        results.append(result)
        atomic_json_save(dict(phase='GPU resource pilots',heartbeat=time.time(),results=results,
                             ram_bytes=psutil.Process().memory_info().rss,
                             gpu_memory_bytes=torch.cuda.max_memory_allocated()),folder/'progress.json')
    for name in ('TabCNNBaseline','FullFrequencyUNet','TruncatedFrequencyUNet'):
        if any(r.get('model')==name for r in results): continue
        setup(); model=getattr(models,name)().cuda(); opt=torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=0)
        torch.cuda.reset_peak_memory_stats(); elapsed=[]
        loader=DataLoader(train,batch_sampler=ResumableBatchSampler(len(train),256,42,0),num_workers=0,
                          generator=torch.Generator().manual_seed(42))
        began=time.perf_counter()
        for i,batch in enumerate(loader):
            guard(); batch={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            opt.zero_grad(set_to_none=True); loss=criterion(base_forward(model,batch),batch['labels'],batch['mask'])
            loss.backward(); opt.step(); torch.cuda.synchronize()
            elapsed.append(time.perf_counter()-began); began=time.perf_counter()
            if i==31: break
        model.eval(); forward=[]
        for i,batch in enumerate(DataLoader(val,batch_size=256,num_workers=0)):
            guard(); began=time.perf_counter()
            with torch.no_grad(): base_forward(model,{k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in batch.items()})
            torch.cuda.synchronize(); forward.append(time.perf_counter()-began)
            if i==15: break
        saved(dict(kind='base',model=name,train_step_seconds=float(np.mean(elapsed[5:])),
                   validation_step_seconds=float(np.mean(forward[3:])),samples=32,
                   vram_peak_bytes=torch.cuda.max_memory_allocated(),fixture_only=True))
        del model,opt,loader; torch.cuda.empty_cache()
    for hybrid in (False,True):
        for window in ((1,33,65,129,257) if hybrid else (65,)):
            if any(r['kind']=='head' and r['hybrid']==hybrid and r['window']==window for r in results): continue
            setup(); model=TemporalHead(1792,mamba=hybrid,mamba_class=mamba_class).cuda()
            opt=torch.optim.AdamW(adamw_groups(model,0),lr=.0003)
            torch.cuda.reset_peak_memory_stats(); train_times=[]; val_times=[]
            length=17 if window==1 else window
            inputs=torch.randn(16,length,1792,device='cuda')
            labels=torch.randint(0,26,(16,17,6),device='cuda'); mask=torch.ones_like(labels,dtype=torch.bool)
            for i in range(12):
                guard(); model.train(); began=time.perf_counter(); opt.zero_grad(set_to_none=True)
                output=model(inputs,independent=window==1)
                if window!=1: output=output[:,(window-17)//2:(window-17)//2+17]
                loss=criterion(output,labels,mask); loss.backward(); opt.step(); torch.cuda.synchronize()
                train_times.append(time.perf_counter()-began)
                model.eval(); began=time.perf_counter()
                with torch.no_grad(): model(inputs,independent=window==1)
                torch.cuda.synchronize(); val_times.append(time.perf_counter()-began)
            saved(dict(kind='head',hybrid=hybrid,window=window,features=1792,fixture_only=True,samples=12,
                       train_step_seconds=float(np.mean(train_times[3:])),validation_step_seconds=float(np.mean(val_times[3:])),
                       vram_peak_bytes=torch.cuda.max_memory_allocated()))
            del model,opt,inputs,labels,mask,output,loss; torch.cuda.empty_cache()
    # Read-only size accounting: only Train/Val counts, no Test predictions.
    train_frames=sum(r['frames'] for r in train.records); val_frames=sum(r['frames'] for r in val.records)
    train_blocks=sum(math.ceil(r['frames']/17) for r in train.records)
    val_blocks=sum(math.ceil(r['frames']/17) for r in val.records)
    base=sum(5*(math.ceil(train_frames/256)*r['train_step_seconds']+math.ceil(val_frames/256)*r['validation_step_seconds'])
             for r in results if r['kind']=='base')
    head={r['window']:r for r in results if r['kind']=='head' and r['hybrid']}
    point=next(r for r in results if r['kind']=='head' and not r['hybrid'])
    def cost(r): return 10*(math.ceil(train_blocks/16)*r['train_step_seconds']+math.ceil(val_blocks/16)*r['validation_step_seconds'])
    worst=max(cost(r) for r in head.values())
    # 3 paired primary comparisons,3 new windows,T1,5 new grid configs,4 seed repeats.
    heads=3*cost(point)+3*cost(head[65])+sum(cost(head[t]) for t in (33,129,257))+cost(head[1])+5*worst+2*worst+2*cost(point)
    extraction=sum(2*math.ceil((train_frames+val_frames)/256)*r['validation_step_seconds'] for r in results if r['kind']=='base')
    result=dict(complete=True,backend=backend,fixture_only=True,results=results,train_frames=train_frames,val_frames=val_frames,
                train_blocks=train_blocks,val_blocks=val_blocks,base_seconds=base,heads_seconds=heads,
                extraction_allowance_seconds=extraction,remaining_seconds=base+heads+extraction,
                reserve_for_final_evaluation_seconds=3600,forecast_multiplier=1.3,
                caveat='Measured disposable pilots, full nineteen-head worst-window forecast; no scientific checkpoint or Test score')
    atomic_json_save(result,folder/'report.json'); train.close(); val.close()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--manifest',required=True)
    p.add_argument('--backend',choices=('official_fused','official_reference'),required=True); args=p.parse_args()
    folder=Path(args.output); folder.mkdir(parents=True,exist_ok=True)
    atomic_json_save(dict(pid=os.getpid(),module='goat_stage.training.pilot_worker',output=str(folder)),folder/'worker_identity.json')
    run(folder,args.manifest,args.backend)


if __name__=='__main__': main()
