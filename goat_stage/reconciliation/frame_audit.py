"""Monitored, resumable audit of exact 16 ms frame targets; no training."""
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import sys

from audio_utils import atomic_json_save
from experiment_runner import stage_logs
from process_monitor import Monitor
from workflow_lock import waiting_workflow_lease
from goat_stage.annotations import AnnotationError
from goat_stage.common import CONFIG,digest,pin,read,resource_check
from .frame_compiler import compile_payloads


def run(config,monitor):
    sys.path.insert(0,config['dependencies'])
    import numpy as np
    import soundfile as sf
    root=Path(config['data_root'])
    folder=root/'goat'/config['experiment_id']
    source=root/'goat/source_v1/GOAT'
    out=folder/'frame_targets_v3'
    out.mkdir(exist_ok=True)
    pin(out/'registration.json',dict(prior_sha256=digest(folder/'registration.json'),
                                     code={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('frame_compiler.py'))},
                                     label_contract='frame k at k*0.016 seconds, onset inclusive / offset exclusive; silence25',
                                     target_equivalence_only=True,training_admitted=False))
    with (source/'metadata.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    results=[]
    for i,row in enumerate(rows):
        resource_check(monitor,folder,config)
        directory=source/'data'/row['item']
        receipt=out/'items'/(row['item']+'.json')
        paths={k:directory/Path(row[k]).name for k in ('gp5_path','unaligned_midi_path','finealigned_midi_path') if row[k]}
        hashes={k:digest(p) for k,p in paths.items()}
        if receipt.exists():
            result=read(receipt)
            if result['source_hashes']!=hashes:
                raise ValueError('Frame source changed')
            if result['candidate'] and digest(result['labels'])!=result['labels_sha256']:
                raise ValueError('Committed frame labels changed')
        else:
            result=dict(item=row['item'],split=row['split'],player=row['player'],source_hashes=hashes,
                        candidate=False,training_admitted=False)
            try:
                if 'finealigned_midi_path' not in paths:
                    raise AnnotationError('missing_fine_aligned_midi')
                audio_path=directory/Path(row['di_audio_path']).name
                info=sf.info(audio_path)
                duration=Fraction(info.frames,info.samplerate)
                frame_count=math.floor(duration/Fraction(2,125))+1
                labels,evidence=compile_payloads(*(paths[k].read_bytes() for k in
                    ('gp5_path','unaligned_midi_path','finealigned_midi_path')),frame_count)
                label_path=out/'items'/(row['item']+'.npy')
                label_path.parent.mkdir(exist_ok=True)
                with label_path.open('wb') as stream:
                    np.save(stream,labels,allow_pickle=False)
                result.update(candidate=True,labels=str(label_path),labels_sha256=digest(label_path),
                              frame_count=frame_count,evidence=evidence,
                              di_identity=dict(path=str(audio_path),frames=info.frames,sample_rate=info.samplerate))
            except AnnotationError as exc:
                result.update(reason=exc.reason,detail=str(exc),all_versions_quarantined=True)
            atomic_json_save(result,receipt)
        results.append(result)
        monitor.update(phase='Unique frame-target audit',completed=i+1,total=len(rows),unit='items',
                       candidates=sum(r['candidate'] for r in results),current_file=row['item'])
    accepted=[r for r in results if r['candidate']]
    report=dict(complete=True,training_admitted=False,items=len(rows),candidates=len(accepted),
                candidate_author_split=dict(Counter(r['split'] for r in accepted)),
                candidate_items=[r['item'] for r in accepted],
                rejection_counts=dict(Counter(r['reason'] for r in results if not r['candidate'])),
                test=[r for r in results if r['split']=='test'],gpu_seconds=0,
                pending='Target-equivalence policy review, audio decode, duplicate components, final split and visual review; no training manifest')
    atomic_json_save(report,out/'report.json')
    print({k:v for k,v in report.items() if k not in ('test','candidate_items')})


def main():
    config=read(CONFIG)
    directory=Path(config['data_root'])/'monitors/goat_mamba/frame_targets_v3'
    with Monitor(directory,'goat_frame_target_audit') as monitor,stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_frame_target_audit',monitor):
            run(config,monitor)


if __name__=='__main__':
    main()
