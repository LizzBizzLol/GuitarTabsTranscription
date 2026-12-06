"""Quantify official fused Mamba variation, without claiming bitwise trajectories."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import hashlib
from pathlib import Path
import time
import torch
from audio_utils import atomic_json_save,atomic_torch_save
from .core import TemporalHead,MaskedTabLoss,adamw_groups
from .engine import rng_state,restore_rng


def values(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def run(out):
    import psutil
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    reference=None; reports=[]
    for repetition in range(3):
        torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        model=TemporalHead(1792,mamba=True).cuda()
        optimizer=torch.optim.AdamW(adamw_groups(model,0),lr=.0003)
        x=torch.randn(16,65,1792,device='cuda'); y=torch.randint(0,26,(16,17,6),device='cuda')
        mask=torch.ones_like(y,dtype=torch.bool)
        loss=MaskedTabLoss().cuda()(model(x)[:,24:41],y,mask); loss.backward()
        gradients={k:p.grad.detach().cpu().clone() for k,p in model.named_parameters()}
        if any(not torch.isfinite(v).all() for v in gradients.values()): raise ValueError('Nonfinite fused gradient')
        optimizer.step(); torch.cuda.synchronize()
        weights=values(model)
        if reference is None:
            reference=dict(gradients=gradients,weights=weights,loss=float(loss))
            atomic_torch_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(True)),out/'state_restore_fixture.pt')
            error=dict(gradient_max_abs=0.,gradient_relative_l2=0.,weight_max_abs=0.,loss_abs=0.)
        else:
            differences=[(gradients[k].double()-v.double()) for k,v in reference['gradients'].items()]
            numerator=sum(float(d.square().sum()) for d in differences)
            denominator=sum(float(v.double().square().sum()) for v in reference['gradients'].values())
            error=dict(gradient_max_abs=max(float(d.abs().max()) for d in differences),
                       gradient_relative_l2=(numerator/max(denominator,1e-30))**.5,
                       weight_max_abs=max(float((weights[k]-v).abs().max()) for k,v in reference['weights'].items()),
                       loss_abs=abs(float(loss)-reference['loss']))
        reports.append(dict(repetition=repetition,loss=float(loss),**error))
        if psutil.Process().memory_info().rss>6*2**30: raise MemoryError('Numeric probe exceeds RAM6GiB')
        atomic_json_save(dict(phase='Fused numeric repeatability',heartbeat=time.time(),samples=reports,
                             ram_bytes=psutil.Process().memory_info().rss,gpu_memory_bytes=torch.cuda.max_memory_allocated()),out/'progress.json')
        del model,optimizer,x,y,mask,loss; torch.cuda.empty_cache()
    restored=torch.load(out/'state_restore_fixture.pt',map_location='cpu',weights_only=True)
    model=TemporalHead(1792,mamba=True).cuda(); optimizer=torch.optim.AdamW(adamw_groups(model,0),lr=.0003)
    model.load_state_dict(restored['model']); optimizer.load_state_dict(restored['optimizer']); restore_rng(restored['rng'])
    same=all(torch.equal(v,values(model)[k]) for k,v in restored['model'].items())
    same &= torch.equal(torch.get_rng_state(),restored['rng']['torch'])
    same &= all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),restored['rng']['cuda']))
    current=optimizer.state_dict()['state']
    for key,state in restored['optimizer']['state'].items():
        for name,value in state.items(): same &= torch.equal(value,current[key][name].cpu())
    stable=all(r['gradient_relative_l2']<=1e-4 and r['weight_max_abs']<=1e-5 for r in reports)
    result=dict(complete=True,compatible=bool(stable and same),state_restore_exact=bool(same),
                bitwise_trajectory_guaranteed=False,native_torch_deterministic_algorithms=True,
                custom_mamba_atomic_reductions_nondeterministic=True,
                declared_thresholds=dict(gradient_relative_l2=1e-4,weight_max_abs=1e-5),samples=reports,
                fixture_only=True,caveat='One-step numeric stability is not proof of equal final F1 or identical resumed trajectories')
    atomic_json_save(result,out/'report.json')
    if not result['compatible']: raise RuntimeError('Fused numeric stability or exact state restoration failed')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    atomic_json_save(dict(pid=os.getpid(),module='goat_stage.training.numeric_probe_worker',output=str(out)),out/'worker_identity.json')
    run(out)


if __name__=='__main__': main()
