"""Repeat the unchanged resource protocol using the verified shared-view backend."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
from pathlib import Path
from audio_utils import atomic_json_save
from .graph_backend import graph_mamba_class
from .pilot_worker import run


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True); parser.add_argument('--manifest',required=True)
    parser.add_argument('--backend',choices=('official_reference_graphs',),required=True); args=parser.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    atomic_json_save(dict(pid=os.getpid(),module='goat_stage.training.graph_pilot_worker',output=str(out)),out/'worker_identity.json')
    import goat_stage.training.official_backend as module
    original=module.reference_mamba_class; module.reference_mamba_class=graph_mamba_class
    import gc,torch
    empty_cache=torch.cuda.empty_cache
    def collect(): gc.collect(); empty_cache()
    torch.cuda.empty_cache=collect
    try: run(out,args.manifest,'official_reference')
    finally:
        module.reference_mamba_class=original
        torch.cuda.empty_cache=empty_cache
    import json
    report=json.loads((out/'report.json').read_text())
    report.update(backend='official_reference_graphs',strict_determinism=True)
    atomic_json_save(report,out/'report.json')


if __name__=='__main__': main()
