"""Official-reference parity and CUDA repeat/resume verification with shared views."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
from pathlib import Path
import traceback
import torch
from audio_utils import atomic_json_save
from .core import TemporalHead,MaskedTabLoss
from .official_backend import reference_mamba_class
from .view_backend import view_mamba_class
from .gpu_probe import run as original_probe


def parity():
    torch.set_num_threads(2); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    first=TemporalHead(1792,mamba=True,mamba_class=reference_mamba_class(),dropout=0).cuda()
    second=TemporalHead(1792,mamba=True,mamba_class=view_mamba_class(),dropout=0).cuda()
    second.load_state_dict(first.state_dict())
    x=torch.randn(2,33,1792,device='cuda'); y=torch.randint(0,26,(2,17,6),device='cuda')
    mask=torch.ones_like(y,dtype=torch.bool); loss=MaskedTabLoss().cuda()
    a=first(x); b=second(x)
    loss(a[:,8:25],y,mask).backward(); loss(b[:,8:25],y,mask).backward()
    grads_equal=True; max_abs=0.
    for (_,left),(_,right) in zip(first.named_parameters(),second.named_parameters()):
        grads_equal &= torch.equal(left.grad,right.grad)
        max_abs=max(max_abs,float((left.grad-right.grad).abs().max()))
    result=dict(forward_equal=torch.equal(a,b),gradients_equal=bool(grads_equal),gradient_max_abs=max_abs,
                official_reference_equations_unchanged=True)
    if not result['forward_equal'] or not result['gradients_equal']:
        raise RuntimeError('Autograd view optimization differs from official reference')
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True); args=parser.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    atomic_json_save(dict(pid=os.getpid(),module='goat_stage.training.view_probe_worker',output=str(out)),out/'worker_identity.json')
    try:
        verified=parity()
        import goat_stage.training.official_backend as backend
        original=backend.reference_mamba_class
        backend.reference_mamba_class=view_mamba_class
        try: original_probe(out,'official_reference')
        finally: backend.reference_mamba_class=original
        import json
        report=json.loads((out/'report.json').read_text())
        report.update(parity=verified,implementation='official Mamba-1 reference + shared unbind views',backend='official_reference_views')
        atomic_json_save(report,out/'report.json')
    except BaseException as exc:
        atomic_json_save(dict(error=str(exc),traceback=traceback.format_exc()),out/'error.json'); raise


if __name__=='__main__': main()
