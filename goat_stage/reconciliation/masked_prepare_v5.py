"""Resumable masked-label admission with all-version PCM/score components."""
from collections import Counter,defaultdict
import csv
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import sys

from audio_utils import atomic_json_save,file_identity
from experiment_runner import stage_logs
from process_monitor import Monitor
from workflow_lock import waiting_workflow_lease
from goat_stage.annotations import AnnotationError
from goat_stage.common import CONFIG,digest,fingerprint,pin,read,resource_check
from .frame_compiler import timed_events
from .masked_compiler import compile_masked


def groups_for(rows,scores,audio):
    parent={r['item']:r['item'] for r in rows}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    seen={}
    for row in rows:
        item=row['item']
        score=scores[item]
        normalized=dict(tracks=[dict(tuning=t['tuning'],offset=t['offset']) for t in score['tracks']],
                        notes=[{k:v for k,v in e.items() if k!='id'} for e in score['events']],
                        repeat_headers=score['repeat_headers'])
        keys=[('score',fingerprint(normalized))]
        keys += [('pcm',a['sample_rate'],a['frames'],a['pcm_sha256']) for a in audio[item]['versions']]
        for key in keys:
            if key in seen: union(item,seen[key])
            else: seen[key]=item
    members=defaultdict(list)
    for item in parent: members[find(item)].append(item)
    groups={item:fingerprint(sorted(members[find(item)])) for item in parent}
    return groups,dict(members)


def run(config,monitor):
    sys.path.insert(0,config['dependencies'])
    import numpy as np
    import soundfile as sf
    root=Path(config['data_root'])
    folder=root/'goat'/config['experiment_id']
    source=root/'goat/source_v1/GOAT'
    out=folder/'masked_v5'
    out.mkdir(exist_ok=True)
    registration=dict(source_downmix='FP32 arithmetic channel mean, matching existing compute_log_mel', previous_revision_sha256=digest(folder/'masked_v4/registration.json'), original_config_sha256=fingerprint(config),prior_registration_sha256=digest(folder/'registration.json'),
                      code={str(p):digest(p) for p in (Path(__file__),Path(__file__).with_name('masked_compiler.py'),Path(__file__).with_name('frame_compiler.py'))},
                      authorization='Lisa explicitly approved masks with coverage reporting on 2026-10-21 in this chat; exclude unproven string-frame labels from loss and metrics. Do not alter existing unmasked receipts.',
                      unknown_label=255,silence_label=25,hop_seconds='2/125',gpu_limit_hours=72,
                      primary='macro_item_active_f1_on_verified_targets_with_coverage',
                      missing_event_policy='Whole affected GP string masked when timing cannot be bounded; no quantized fallback/interpolation.')
    pin(out/'registration.json',registration)
    with (source/'metadata.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    import shutil
    for category in ('items','audio'):
        destination=out/category; destination.mkdir(exist_ok=True)
        for previous in (folder/'masked_v4'/category).glob('*.json'):
            target=destination/previous.name
            if not target.exists(): shutil.copyfile(previous,target)
    results,scores={},{ }
    for i,row in enumerate(rows):
        resource_check(monitor,folder,config)
        item=row['item']
        raw=read(folder/'reconciliation_v2/items'/(item+'.json'))
        scores[item]=raw['score']
        directory=source/'data'/item
        receipt=out/'items'/(item+'.json')
        identities={k:digest(directory/Path(row[k]).name) for k in
                    ('gp5_path','unaligned_midi_path','finealigned_midi_path') if row[k]}
        if identities!=raw['source_hashes']:
            raise ValueError('Source changed after lossless reconciliation')
        if receipt.exists():
            result=read(receipt)
            if result['source_hashes']!=identities: raise ValueError('Masked source changed')
            if result['candidate']:
                for key in ('labels','mask'):
                    if digest(result[key])!=result[key+'_sha256']: raise ValueError('Masked cache changed')
        else:
            result=dict(item=item,author_split=row['split'],player=row['player'],source_hashes=identities,candidate=False)
            try:
                if not row['finealigned_midi_path']: raise AnnotationError('missing_fine_aligned_midi')
                info=sf.info(directory/Path(row['di_audio_path']).name)
                count=math.floor(Fraction(info.frames,info.samplerate)/Fraction(2,125))+1
                q=timed_events((directory/Path(row['unaligned_midi_path']).name).read_bytes())
                a=timed_events((directory/Path(row['finealigned_midi_path']).name).read_bytes())
                labels,mask,evidence=compile_masked(raw['score'],q,a,count)
                if not evidence['coverage']['active_string_frames']:
                    raise AnnotationError('no_verified_active_targets')
                for key,value in (('labels',labels),('mask',mask)):
                    p=out/'items'/(item+'_'+key+'.npy'); p.parent.mkdir(exist_ok=True)
                    with p.open('wb') as stream: np.save(stream,value,allow_pickle=False)
                    result[key]=str(p); result[key+'_sha256']=digest(p)
                result.update(candidate=True,frames=count,evidence=evidence)
            except AnnotationError as exc:
                result.update(reason=exc.reason,detail=str(exc),all_versions_quarantined=True)
            atomic_json_save(result,receipt)
        results[item]=result
        monitor.update(phase='Masked frame targets',completed=i+1,total=len(rows),unit='items',
                       candidates=sum(r['candidate'] for r in results.values()),current_file=item)
    audio={}
    for i,row in enumerate(rows):
        item=row['item']; versions=[]
        receipt=out/'audio'/(item+'.json')
        directory=source/'data'/item
        keys=['di_audio_path']+[f'amp_audio_path_{n}' for n in range(1,6)]
        paths=[directory/Path(row[k]).name for k in keys]
        ids=[file_identity(p) for p in paths]
        resource_check(monitor,folder,config)
        if receipt.exists():
            record=read(receipt)
            if record['source_identities']!=ids: raise ValueError('Audio source changed')
        else:
            for vi,path in enumerate(paths):
                h=hashlib.sha256(); frames=0
                with sf.SoundFile(path) as stream:
                    sr,channels,total=stream.samplerate,stream.channels,len(stream)
                    if channels<1: raise ValueError('Empty channel layout: '+str(path))
                    for block in stream.blocks(blocksize=65536,dtype='float32',always_2d=True):
                        if not np.isfinite(block).all(): raise ValueError('Nonfinite decoded audio')
                        h.update(np.ascontiguousarray(block.mean(axis=1,keepdims=True).astype('<f4',copy=False)).tobytes())
                        frames+=len(block); resource_check(monitor,folder,config)
                    if frames!=total or not frames: raise ValueError('Incomplete audio decode')
                versions.append(dict(version='di' if vi==0 else f'amp_{vi}',path=str(path),frames=frames,
                                     sample_rate=sr,channels=channels,pcm_sha256=h.hexdigest()))
                monitor.update(phase='Full real-audio decoding and PCM duplicate audit',completed=i*6+vi+1,
                               total=len(rows)*6,unit='recordings',current_file=str(path))
            if len({Fraction(a['frames'],a['sample_rate']) for a in versions})!=1:
                results[item].update(candidate=False,reason='audio_version_duration_mismatch')
            record=dict(item=item,source_identities=ids,versions=versions)
            atomic_json_save(record,receipt)
        audio[item]=record
    groups,components=groups_for(rows,scores,audio)
    test_groups={groups[r['item']] for r in rows if r['split']=='test'}
    candidates=[]; excluded=[]
    for row in rows:
        item=row['item']; r=results[item]
        if not r['candidate']: continue
        if row['split']!='test' and groups[item] in test_groups:
            excluded.append(dict(item=item,reason='component_touches_author_test'))
            continue
        r=dict(r,group=groups[item],audio=audio[item]['versions'])
        candidates.append(r)
    train_groups=sorted({r['group'] for r in candidates if r['author_split']!='test'},
                        key=lambda g:fingerprint(dict(seed=42,group=g)))
    val=set(train_groups[:math.ceil(.2*len(train_groups))])
    for r in candidates:
        r['split']='test' if r['author_split']=='test' else 'val' if r['group'] in val else 'train'
    parts=Counter(r['split'] for r in candidates)
    coverage={s:dict(verified_string_frames=sum(r['evidence']['coverage']['verified_string_frames'] for r in candidates if r['split']==s),
                     total_string_frames=sum(r['evidence']['coverage']['total_string_frames'] for r in candidates if r['split']==s),
                     active_string_frames=sum(r['evidence']['coverage']['active_string_frames'] for r in candidates if r['split']==s))
              for s in ('train','val','test')}
    for c in coverage.values(): c['verified_fraction']=c['verified_string_frames']/c['total_string_frames'] if c['total_string_frames'] else 0
    report=dict(complete=True,training_admitted=False,protocol_amendment='masked_v5',candidate_split=dict(parts),
                coverage=coverage,test_original=7,test_retained=parts['test'],original_player='player1',
                quarantine=[dict(item=r['item'],reason=r['reason']) for r in results.values() if not r['candidate']],
                leakage_exclusions=excluded,components=components,items=candidates,
                decoded_real_recordings=len(rows)*6,gpu_seconds=0,
                pending='Visual review of masked targets, resource/environment pilots and registered queue forecast; no GPU training yet')
    atomic_json_save(report,out/'report.json')
    monitor.update(phase='Masked data ready for visual review',completed=len(candidates),total=len(candidates),unit='items')
    print({k:v for k,v in report.items() if k not in ('items','quarantine','components')})


def main():
    config=read(CONFIG)
    directory=Path(config['data_root'])/'monitors/goat_mamba/masked_v5'
    with Monitor(directory,'goat_masked_admission') as monitor,stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_masked_admission',monitor):
            run(config,monitor)


if __name__=='__main__': main()
