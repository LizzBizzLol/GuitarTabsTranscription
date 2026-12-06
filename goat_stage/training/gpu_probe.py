"""WSL-only official Mamba-1 CUDA compatibility; synthetic fixtures, not scores."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback


def state_digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def verify_resume(out,mamba_class,backend):
    import torch
    from torch.utils.data import Dataset
    from goat_stage.training.core import TemporalHead,adamw_groups
    from goat_stage.training.engine import train_epochs
    class Fixture(Dataset):
        def __len__(self): return 5
        def __getitem__(self,i):
            g=torch.Generator().manual_seed(88+i)
            return dict(features=torch.randn(65,1792,generator=g),
                        labels=torch.full((17,6),i%25,dtype=torch.long),mask=torch.ones(17,6,dtype=torch.bool))
    def fresh():
        torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        model=TemporalHead(1792,mamba=True,mamba_class=mamba_class).cuda()
        return model,torch.optim.AdamW(adamw_groups(model,0),lr=.0003)
    def forward(model,batch): return model(batch['features'])[:,24:41]
    options=dict(data=Fixture(),identity=dict(fixture=True,backend=backend),epochs=2,batch_size=2,seed=42,forward=forward)
    a,oa=fresh(); complete=train_epochs(a,oa,checkpoint=out/'fixture_full.pt',**options)
    expected=state_digest(a)
    expected_opt=oa.state_dict()
    del a,oa; torch.cuda.empty_cache()
    b,ob=fresh(); cursor=[0]
    def batch(state): cursor[0]=state['global_step']
    train_epochs(b,ob,checkpoint=out/'fixture_resume.pt',stop=lambda:cursor[0]>=2,on_batch=batch,**options)
    del b,ob; torch.cuda.empty_cache()
    c,oc=fresh(); resumed=train_epochs(c,oc,checkpoint=out/'fixture_resume.pt',**options)
    if resumed!=complete or state_digest(c)!=expected:
        raise RuntimeError('Official Mamba CUDA committed-batch resume differs from continuous run')
    for key,value in expected_opt['state'].items():
        for name,tensor in value.items():
            if not torch.equal(tensor,oc.state_dict()['state'][key][name]):
                raise RuntimeError('Official Mamba optimizer resume differs')
    return True


def run(out,backend):
    import torch
    import psutil
    import importlib
    from mamba_ssm.modules.mamba_simple import Mamba
    if backend=='official_reference':
        from goat_stage.training.official_backend import reference_mamba_class
        Mamba=reference_mamba_class()
    from goat_stage.training.core import TemporalHead,MaskedTabLoss,adamw_groups
    from audio_utils import atomic_json_save
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if not torch.cuda.is_available(): raise RuntimeError('WSL CUDA unavailable')
    device=torch.cuda.get_device_properties(0)
    samples=[]; started=time.monotonic()
    for repetition in range(3):
        torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        model=TemporalHead(1792,mamba=True,mamba_class=Mamba).cuda().train()
        optimizer=torch.optim.AdamW(adamw_groups(model,0),lr=.0003)
        features=torch.randn(16,65,1792,device='cuda')
        labels=torch.randint(0,26,(16,17,6),device='cuda')
        mask=torch.ones_like(labels,dtype=torch.bool); mask[0,0,0]=False; labels[0,0,0]=255
        before=state_digest(model)
        logits=model(features)[:,24:41]
        loss=MaskedTabLoss().cuda()(logits,labels,mask)
        loss.backward()
        gradients=hashlib.sha256()
        for parameter in model.parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError('Missing/nonfinite official Mamba gradient')
            gradients.update(parameter.grad.detach().cpu().contiguous().numpy().tobytes())
        optimizer.step(); torch.cuda.synchronize()
        ram=psutil.Process().memory_info().rss
        if ram>6*2**30: raise MemoryError('WSL worker exceeds RAM6GiB')
        sample=dict(repetition=repetition,initial=before,loss=float(loss),gradient_sha256=gradients.hexdigest(),
                    after=state_digest(model),ram_bytes=ram,vram_peak_bytes=torch.cuda.max_memory_allocated())
        samples.append(sample)
        atomic_json_save(dict(phase='official Mamba-1 repeatability',samples=samples,heartbeat=time.time()),out/'progress.json')
        del model,optimizer,features,labels,mask,logits,loss; torch.cuda.empty_cache()
    same=all((r['initial'],r['loss'],r['gradient_sha256'],r['after'])==
             (samples[0]['initial'],samples[0]['loss'],samples[0]['gradient_sha256'],samples[0]['after']) for r in samples)
    backend_hashes={}
    for name in ('mamba_ssm.modules.mamba_simple','mamba_ssm.ops.selective_scan_interface','selective_scan_cuda','causal_conv1d_cuda'):
        module=importlib.import_module(name)
        path=Path(module.__file__)
        with path.open('rb') as stream: backend_hashes[name]=hashlib.file_digest(stream,'sha256').hexdigest()
    result=dict(complete=True,compatible=same,strict_bitwise_repeatability=same,device=device.name,
                capability=list(torch.cuda.get_device_capability()),torch=torch.__version__,cuda=torch.version.cuda,
                implementation='official Mamba-1 2.2.4; '+backend,
                backend_sha256=backend_hashes,fixture_only=True,samples=samples,elapsed_seconds=time.monotonic()-started)
    if same: result['exact_cuda_resume']=verify_resume(out,Mamba,backend)
    atomic_json_save(result,out/'report.json')
    if not same: raise RuntimeError('Official Mamba-1 is not bitwise-repeatable; do not weaken determinism without Lisa')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True)
    p.add_argument('--backend',choices=('official_fused','official_reference'),default='official_fused'); args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    (out/'worker_identity.json').write_text(json.dumps(dict(pid=os.getpid(),module='goat_stage.training.gpu_probe',output=str(out))))
    try: run(out,args.backend)
    except BaseException as exc:
        (out/'error.json').write_text(json.dumps(dict(error=str(exc),traceback=traceback.format_exc()),ensure_ascii=True,indent=2))
        raise


if __name__=='__main__': main()
