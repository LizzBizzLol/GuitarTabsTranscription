"""Single registered final Test phase, resumable by completed audio receipts."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from .artifact_io import atomic_json_save
import models
from .core import FrameRecords,SequenceBlocks,TemporalHead,active_metrics,base_forward,head_forward
from .graph_backend import graph_mamba_class


def local(p): return '/mnt/'+p[0].lower()+'/'+p[3:].replace('\\','/') if len(p)>2 and p[1]==':' else p
def read(p): return json.loads(Path(p).read_text())
def digest(p):
    with Path(p).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def run(out,registry_path):
    import psutil,gc
    registry_path=Path(registry_path); registry=read(registry_path); registry_sha=digest(registry_path)
    if not registry['all_checkpoints_frozen_before_test']: raise ValueError('Test registry is not frozen')
    marker=out/'test_opened.json'
    identity=dict(final_registry_sha256=registry_sha,comparisons=[r['id'] for r in registry['comparisons']])
    if marker.exists():
        if read(marker)!=identity: raise ValueError('Test registry changed after first opening')
    else: atomic_json_save(identity,marker)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    outputs=[]
    for comparison in registry['comparisons']:
        request=comparison['request']; base=request['kind']=='base'
        checkpoint=Path(local(comparison['checkpoint']))
        if digest(checkpoint)!=comparison['sha256']: raise ValueError('Final checkpoint changed')
        manifest_path=Path(local(request['manifest']))
        if digest(manifest_path)!=request['manifest_sha256']: raise ValueError('Test data cache changed')
        records=[{k:local(v) if k in ('features','labels','mask') else v for k,v in r.items()}
                 for r in read(manifest_path)['records'] if r['split']=='test']
        model=getattr(models,request['model'])() if base else TemporalHead(request['feature_dim'],mamba=request['kind']=='mamba',mamba_class=graph_mamba_class())
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True); model.load_state_dict(saved['model']); model.cuda().eval()
        torch.cuda.reset_peak_memory_stats(); receipts=[]
        for record in records:
            for key in ('features','labels','mask'):
                if digest(record[key])!=record[key+'_sha256']: raise ValueError('Registered Test input changed')
            receipt=out/'receipts'/comparison['id']/(record['item']+'_'+record['version']+'.json')
            source=dict(registry_sha256=registry_sha,checkpoint_sha256=comparison['sha256'],
                        features_sha256=record['features_sha256'],mask_sha256=record['mask_sha256'],labels_sha256=record['labels_sha256'])
            if receipt.exists():
                result=read(receipt)
                if result['source']!=source: raise ValueError('Completed Test receipt identity changed')
                receipts.append(result); continue
            data=FrameRecords([record],mmap_limit=2**30) if base else SequenceBlocks([record],request['window'],mmap_limit=2**30)
            counts=torch.zeros(6,26,26,dtype=torch.int64); begin=time.perf_counter()
            try:
                with torch.no_grad():
                    for batch in DataLoader(data,batch_size=256 if base else 16,num_workers=0):
                        if (out/'stop.request').exists(): raise InterruptedError('Test stopped; completed receipts retained')
                        if psutil.Process().memory_info().rss>6*2**30: raise MemoryError('Test worker exceeds6GiB RAM')
                        cuda=dict(batch,features=batch['features'].cuda())
                        logits=base_forward(model,cuda) if base else head_forward(model,cuda,request['window'])
                        if not torch.isfinite(logits).all(): raise ValueError('Nonfinite final Test logits')
                        prediction=logits.argmax(-1).cpu()
                        for s in range(6):
                            valid=batch['mask'][...,s]
                            ids=batch['labels'][...,s][valid]*26+prediction[...,s][valid]
                            counts[s]+=torch.bincount(ids,minlength=26*26).reshape(26,26)
            finally: data.close()
            known_mask=np.load(record['mask'],mmap_mode='r'); known=int(known_mask.sum()); known_mask._mmap.close()
            if int(counts.sum())!=known: raise ValueError('Test target coverage differs across models')
            result=dict(source=source,item=record['item'],version=record['version'],group=record['group'],
                        metrics=active_metrics(counts),confusion=counts.tolist(),elapsed_seconds=time.perf_counter()-begin)
            atomic_json_save(result,receipt); receipts.append(result)
            atomic_json_save(dict(phase='Registered final Test',comparison=comparison['id'],completed=len(receipts),total=len(records),unit='recordings',
                                 heartbeat=time.time(),ram_bytes=psutil.Process().memory_info().rss,gpu_memory_bytes=torch.cuda.max_memory_allocated()),out/'progress.json')
        by_item=defaultdict(list); groups={}
        for r in receipts: by_item[r['item']].append(r['metrics']['active_f1']); groups[r['item']]=r['group']
        if any(len(v)!=6 for v in by_item.values()): raise ValueError('Incomplete final Test versions')
        pooled=sum(torch.tensor(r['confusion']) for r in receipts)
        result=dict(id=comparison['id'],request=request,macro_item_active_f1=float(np.mean([np.mean(v) for v in by_item.values()])),
                    pooled=active_metrics(pooled),per_string=[active_metrics(c.unsqueeze(0)) for c in pooled],
                    items={item:dict(active_f1=float(np.mean(values)),group=groups[item]) for item,values in by_item.items()},
                    di_active_f1=float(np.mean([r['metrics']['active_f1'] for r in receipts if r['version']=='di'])),
                    amp_active_f1=float(np.mean([r['metrics']['active_f1'] for r in receipts if r['version']!='di'])),
                    inference_seconds=sum(r['elapsed_seconds'] for r in receipts),inputs_cached=True,
                    backbone_features_cached=not base,vram_peak_bytes=torch.cuda.max_memory_allocated())
        atomic_json_save(result,out/(comparison['id']+'.json')); outputs.append(result)
        del model,saved; gc.collect(); torch.cuda.empty_cache()
    atomic_json_save(dict(complete=True,final_registry_sha256=registry_sha,comparisons=outputs,
                         no_further_tuning_authorized=True),out/'report.json')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--registry',required=True)
    p.add_argument('--backend',choices=('official_reference_graphs',),required=True); args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    atomic_json_save(dict(pid=os.getpid(),module='goat_stage.training.eval_worker',output=str(out)),out/'worker_identity.json')
    run(out,args.registry)


if __name__=='__main__': main()
