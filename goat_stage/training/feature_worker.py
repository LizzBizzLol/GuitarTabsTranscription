"""Compact frozen-backbone features with per-record and committed-prefix receipts."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .artifact_io import atomic_json_save
import models
from .core import FrozenFeatures


def local(p): return '/mnt/'+p[0].lower()+'/'+p[3:].replace('\\','/') if len(p)>2 and p[1]==':' else p
def read(p): return json.loads(Path(p).read_text())
def digest(p):
    with Path(p).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def prefix_hash(a,n): return hashlib.sha256(np.ascontiguousarray(a[:n]).tobytes()).hexdigest()


def run(out,request_path,backend):
    import psutil
    request=read(request_path)
    if request['backend']!=backend: raise ValueError('Frozen feature backend changed')
    manifest=Path(local(request['manifest'])); registry=Path(local(request['frozen_registry']))
    if digest(manifest)!=request['manifest_sha256'] or digest(registry)!=request['frozen_registry_sha256']:
        raise ValueError('Frozen extraction registry changed')
    fixed=read(registry)
    names=('TabCNNBaseline','FullFrequencyUNet','TruncatedFrequencyUNet')
    if set(fixed)!=set(names): raise ValueError('All three best checkpoints must be frozen first')
    name=request['model']; saved_best=Path(local(fixed[name]['checkpoint']))
    if digest(saved_best)!=fixed[name]['sha256']: raise ValueError('Frozen best checkpoint changed')
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    model=getattr(models,name)(); checkpoint=torch.load(saved_best,map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model']); extractor=FrozenFeatures(model,name).cuda()
    before={k:v.clone() for k,v in model.state_dict().items()}
    width={'TabCNNBaseline':1024,'FullFrequencyUNet':256,'TruncatedFrequencyUNet':1792}[name]
    records=[]; source=read(manifest)['records']; steps=0; last_saved=time.monotonic()
    for ri,r in enumerate(source):
        directory=out/r['item']/r['version']; directory.mkdir(parents=True,exist_ok=True)
        receipt=directory/'record.json'
        if receipt.exists():
            record=read(receipt)
            if record['backbone_sha256']!=fixed[name]['sha256'] or record['input_features_sha256']!=r['features_sha256']:
                raise ValueError('Frozen cache source differs')
            if digest(record['features'])!=record['features_sha256']: raise ValueError('Frozen cache changed')
            records.append(record); continue
        x=np.load(local(r['features']),mmap_mode='r',allow_pickle=False)
        if digest(local(r['features']))!=r['features_sha256']: raise ValueError('Mel input changed')
        target=directory/'features.npy'; partial=directory/'features.npy.partial'; state_path=directory/'cursor.json'
        state=read(state_path) if state_path.exists() else dict(next_frame=0,backbone_sha256=fixed[name]['sha256'],prefix_sha256=hashlib.sha256(b'').hexdigest(),compute_seconds=0.)
        compute_seconds=state.get('compute_seconds',0.)
        if state['backbone_sha256']!=fixed[name]['sha256']: raise ValueError('Prefix backbone differs')
        existing=target if target.exists() else partial
        if existing.exists():
            cache=np.load(existing,mmap_mode='r+',allow_pickle=False)
            if cache.shape!=(r['frames'],width) or cache.dtype!=np.float32 or prefix_hash(cache,state['next_frame'])!=state['prefix_sha256']:
                raise ValueError('Committed frozen prefix changed')
        else:
            if state['next_frame']: raise ValueError('Committed frozen prefix missing')
            cache=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(r['frames'],width))
        def commit(cursor):
            cache.flush()
            atomic_json_save(dict(next_frame=cursor,backbone_sha256=fixed[name]['sha256'],prefix_sha256=prefix_hash(cache,cursor),compute_seconds=compute_seconds),state_path)
        try:
            for start in range(state['next_frame'],len(x),256):
                end=min(start+256,len(x))
                began=time.perf_counter()
                with torch.no_grad(): result=extractor(torch.from_numpy(np.array(x[start:end],copy=True)).cuda().unsqueeze(1))
                if not torch.isfinite(result).all(): raise ValueError('Nonfinite frozen features')
                computed=result.cpu().numpy(); compute_seconds+=time.perf_counter()-began
                cache[start:end]=computed; steps+=1
                ram=psutil.Process().memory_info().rss
                if ram>6*2**30: raise MemoryError('Feature worker exceeds RAM6GiB')
                disk=os.statvfs(out)
                if disk.f_bavail*disk.f_frsize<100*2**30: raise OSError('Disk reserve below100GiB')
                stop=(out/'stop.request').exists()
                if stop or steps%1000==0 or time.monotonic()-last_saved>=300:
                    commit(end); last_saved=time.monotonic()
                atomic_json_save(dict(phase='Frozen features',model=name,completed=ri*100+end/len(x)*100,total=len(source)*100,
                    unit='record-percent',heartbeat=time.time(),ram_bytes=ram,gpu_memory_bytes=torch.cuda.max_memory_allocated(),
                    current_file=r['item']+'/'+r['version']),out/'progress.json')
                if stop: raise InterruptedError('Frozen feature prefix committed')
            commit(len(x))
            with torch.no_grad(): direct=extractor(torch.from_numpy(np.array(x[:min(256,len(x))],copy=True)).cuda().unsqueeze(1)).cpu()
            if not torch.equal(direct,torch.from_numpy(np.array(cache[:len(direct)],copy=True))):
                raise ValueError('Cached frozen features differ from direct extraction')
        finally:
            x._mmap.close(); cache._mmap.close()
        if not target.exists(): os.replace(partial,target)
        record=dict(r,features=str(target),features_sha256=digest(target),feature_dim=width,
                    input_features_sha256=r['features_sha256'],backbone_sha256=fixed[name]['sha256'],feature_compute_seconds=compute_seconds)
        atomic_json_save(record,receipt); records.append(record)
    if any(not torch.equal(v,before[k]) for k,v in model.state_dict().items()): raise ValueError('Frozen weights/BN changed')
    if any(p.grad is not None or p.requires_grad for p in model.parameters()): raise ValueError('Frozen backbone acquired gradients')
    atomic_json_save(dict(complete=True,feature_dim=width,backbone=name,backbone_sha256=fixed[name]['sha256'],
                         records=records,cache_matches_direct=True,frozen_weights_bn_unchanged=True,
                         test_metrics_computed=False),out/'manifest.json')
    atomic_json_save(dict(complete=True,feature_dim=width,records=len(records),manifest_sha256=digest(out/'manifest.json'),
                         frozen_weights_bn_unchanged=True,cache_matches_direct=True,test_evaluated=False),out/'report.json')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--request',required=True)
    p.add_argument('--backend',choices=('official_reference_views','official_reference_graphs'),required=True); args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    atomic_json_save(dict(pid=os.getpid(),module='goat_stage.training.feature_worker',output=str(out)),out/'worker_identity.json')
    run(out,args.request,args.backend)


if __name__=='__main__': main()
