"""Frozen-model external GuitarSet evaluation, resumable at whole-track boundaries."""
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
import unicodedata

import numpy as np
import torch

from audio_utils import AudioConfig, atomic_json_save, file_identity
from dataset import GuitarDataset
from dev_audio_examples import first_errors, export_clip
from dev_diagnostics import checkpoint_model, confusion_metrics, read_only_eval
from experiment_runner import MODEL_ORDER, seed_all, stage_logs
from packed_dataset import sha256
from process_monitor import Monitor, read_json_snapshot, require_space
from profile_workflow import memory_sample
from visualizer import extract_feature_maps
from workflow_lock import waiting_workflow_lease

EXPERIMENTS=('dev_lr0003_seed42_20261014-2338','dev_wd0001_seed42_20261015-night')
SETTINGS=dict(batch_size=256,context_frames=1,seed=42,device='cuda',precision='float32',
              num_workers=0,silence_weight=.1,bootstrap_repeats=1000)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def save_receipt(path, identity, value):
    atomic_json_save(dict(identity=identity,value=value,sha256=fingerprint(value)),path)


def load_receipt(path, identity):
    if not path.exists():
        return None
    saved=read_json_snapshot(path)
    if saved.get('identity')!=identity or saved.get('sha256')!=fingerprint(saved.get('value')):
        raise ValueError('Changed/corrupt evaluation receipt: '+str(path))
    return saved['value']


def stop_check(monitor):
    if monitor.stopping():
        raise InterruptedError('External evaluation stopped; completed tracks retained')
    monitor.update()


def add_confusion(confusion, targets, predictions):
    targets=targets.detach().cpu();predictions=predictions.detach().cpu()
    if targets.shape!=predictions.shape or targets.ndim!=2 or targets.shape[1]!=6:
        raise ValueError('Expected [B,6] targets and predictions')
    if targets.dtype!=torch.long or predictions.dtype!=torch.long or min(int(targets.min()),int(predictions.min()))<0 or max(int(targets.max()),int(predictions.max()))>25:
        raise ValueError('Expected long labels in 0..25')
    codes=torch.arange(6)[None,:]*676+targets*26+predictions
    confusion += torch.bincount(codes.flatten(),minlength=4056).reshape(6,26,26)


def metrics(confusion, loss_sum, frames):
    result=confusion_metrics(confusion)
    c=torch.as_tensor(confusion)
    if not frames or not torch.equal(c.sum((1,2)),torch.full((6,),frames)):
        raise ValueError('Confusion matrices do not cover every frame/string')
    result.update(frames=frames,loss=loss_sum/frames,
                  ref_silence_ratio=int(c[:,25,:].sum())/(frames*6),
                  pred_silence_ratio=int(c[:,:,25].sum())/(frames*6))
    if not math.isfinite(result['loss']):
        raise ValueError('Nonfinite external loss')
    return result


def bootstrap_counts(group_counts, draws):
    values=np.asarray(group_counts,dtype=np.int64)
    sampled=values[draws].sum(axis=1)
    denom=2*sampled[:,0]+sampled[:,1]+sampled[:,2]
    f1=np.divide(2*sampled[:,0],denom,out=np.zeros(len(denom),dtype=float),where=denom!=0)
    return np.quantile(f1,[.025,.975]).tolist()


def aggregate_tracks(rows, group_ids, draws):
    full=torch.zeros(6,26,26,dtype=torch.long);loss=0.;frames=0;groups={key:defaultdict(list) for key in ('performer_id','composition_id','performance_style')}
    for row in rows:
        full+=torch.tensor(row['confusion']);loss+=row['loss_sum'];frames+=row['frames']
        for key in groups:
            groups[key][row[key]].append(row)
    result=metrics(full,loss,frames)
    result['macro_track_active_f1']=sum(confusion_metrics(row['confusion'])['aggregate']['active_f1'] for row in rows)/len(rows)
    result['groups']={}
    for key,partitions in groups.items():
        result['groups'][key]={name:metrics(sum((torch.tensor(r['confusion']) for r in part),torch.zeros_like(full)),
                                              sum(r['loss_sum'] for r in part),sum(r['frames'] for r in part)) for name,part in sorted(partitions.items())}
    counts=[result['groups']['composition_id'][name]['aggregate'] for name in group_ids]
    result['active_f1_ci95']=bootstrap_counts([[r['tp'],r['fp'],r['fn']] for r in counts],draws)
    result['bootstrap']=dict(unit='composition_id',groups=len(group_ids),repeats=len(draws),seed=42)
    result['first_errors']={}
    for kind in ('missed','false','wrong'):
        found=next((dict(track=i,**row['first_errors'][kind]) for i,row in enumerate(rows) if row['first_errors'].get(kind) is not None),None)
        result['first_errors'][kind]=found
    return result


def evaluate_variant(model, data, records, folder, identity, monitor, group_ids, draws, device='cuda', parent_update=lambda n:None):
    from train_utils import GuitarTabLoss
    folder=Path(folder);(folder/'tracks').mkdir(parents=True,exist_ok=True)
    model.to(device);criterion=GuitarTabLoss(.1).to(device)
    completed=0;rows=[];total=sum(r['frames'] for r in records);started=time.perf_counter()
    with read_only_eval(model):
        for track,record in enumerate(records):
            stop_check(monitor)
            path=folder/'tracks'/f'{track:04d}.json';row=load_receipt(path,identity)
            if row is None:
                features,targets=data._load_track(track)
                if features.shape!=(record['frames'],256) or targets.shape!=(record['frames'],6):
                    raise ValueError('Track/grid shape mismatch')
                confusion=torch.zeros(6,26,26,dtype=torch.long);loss_sum=0.;errors={};track_start=time.perf_counter()
                for start in range(0,len(targets),256):
                    stop_check(monitor)
                    f=features[start:start+256].unsqueeze(1).to(device)
                    y=targets[start:start+256].to(device)
                    logits=model(f)
                    if logits.shape!=(len(y),6,26) or not torch.isfinite(logits).all():
                        raise ValueError('Nonfinite or invalid logits')
                    loss_sum+=float(criterion(logits,y))*len(y)
                    predictions=logits.argmax(-1).cpu();add_confusion(confusion,y,predictions)
                    for kind,position in first_errors(y.cpu(),predictions).items():
                        if kind not in errors and position is not None:
                            errors[kind]=dict(frame=start+position[0],string_index=position[1])
                    done=completed+min(start+256,len(targets));parent_update(done)
                    monitor.update(total=total,completed=done,unit='frames',track=track+1,total_tracks=len(records),
                                   current_file=record['audio_path'],phase='External inference; no training',
                                   loss=loss_sum/min(start+256,len(targets)))
                    if device=='cuda':
                        m=memory_sample()
                        if m['ram_bytes']>6*2**30:
                            raise MemoryError('Evaluation exceeds 6 GiB RAM')
                        monitor.update(ram_bytes=m['ram_bytes'],gpu_memory_bytes=m['gpu_peak_bytes'],free_gpu_bytes=m['gpu_free_bytes'])
                row=dict(audio_path=record['audio_path'],frames=len(targets),confusion=confusion.tolist(),loss_sum=loss_sum,
                         first_errors=errors,seconds=time.perf_counter()-track_start,
                         **{key:record[key] for key in ('performer_id','composition_id','performance_style')})
                metrics(confusion,loss_sum,len(targets))
                save_receipt(path,identity,row)
                monitor.event('track_completed',track=track,audio=record['audio_path'],frames=row['frames'])
            if row['audio_path']!=record['audio_path'] or row['frames']!=record['frames']:
                raise ValueError('Track receipt belongs to a different record')
            metrics(row['confusion'],row['loss_sum'],row['frames'])
            rows.append(row);completed+=row['frames'];parent_update(completed)
            monitor.update(total=total,completed=completed,unit='frames',last_success=record['audio_path'])
    data.assert_unchanged()
    result=aggregate_tracks(rows,group_ids,draws)
    result.update(complete=True,seconds_recorded=sum(r['seconds'] for r in rows),resume_wall_seconds=time.perf_counter()-started)
    save_receipt(folder/'result.json',identity,result)
    return result


def fixed_examples(data,records):
    result=[]
    for performer in ('00','02','04'):
        for i,row in enumerate(records):
            if row['performer_id']!=performer:
                continue
            _,labels=data._load_track(i)
            active=torch.nonzero((labels[63:]!=25).any(1))
            if len(active):
                result.append(dict(track=i,frame=63+int(active[0]),performer_id=performer));break
        else:
            raise ValueError('No fixed sounding example for performer '+performer)
    return result


def export_examples(model,data,records,fixed,result,folder,identity,monitor,device):
    folder.mkdir(parents=True,exist_ok=True)
    receipt=load_receipt(folder/'complete.json',identity)
    if receipt:
        if any(not Path(p).exists() or sha256(p)!=value for p,value in receipt['outputs'].items()):
            raise ValueError('Example artifacts changed')
        return receipt['cases']
    from guitarset_evaluation_report import example_plot, feature_plot
    definitions=[dict(item,category='fixed') for item in fixed]
    definitions += [dict(item,category=kind) for kind,item in result['first_errors'].items() if item is not None]
    cases=[]
    with read_only_eval(model):
        for i,item in enumerate(definitions):
            stop_check(monitor)
            features,labels=data._load_track(item['track'])
            case=export_clip(data.records[item['track']],features,labels,item['frame'],folder,f'case_{i:02d}')
            case.update(**item)
            indices=case['frames'];f=features[indices[0]:indices[-1]+1].unsqueeze(1).to(device)
            prediction=model(f).argmax(-1).cpu()
            case['predictions']={'model':prediction.tolist()}
            maps=extract_feature_maps(model,features[item['frame']].reshape(1,1,256).to(device)) if item['category']=='fixed' else {}
            if maps:
                feature_plot(maps,folder/f'features_{i:02d}.png',folder.parent.name,item)
            example_plot(case,folder/f'case_{i:02d}.png',folder.parent.name)
            cases.append(case)
    atomic_json_save(cases,folder/'examples.json')
    from guitarset_evaluation_report import listen_index
    listen_index(folder,cases)
    outputs={str(p):sha256(p) for p in folder.iterdir() if p.is_file() and p.name!='complete.json'}
    save_receipt(folder/'complete.json',identity,dict(cases=cases,outputs=outputs))
    return cases


def verified_sources(root,manifest,monitor):
    reference=read_json_snapshot(root/'research'/'research_20261015_v4'/'identity.json')['inputs']
    paths={}
    for row in manifest['records']:
        for kind in ('audio','annotation'):
            path=Path(row[kind+'_path']);expected=row['signature'][kind]
            if file_identity(path)!=expected:
                raise ValueError('GuitarSet source identity changed')
            paths[str(path)]=reference[str(path)]
        for kind in ('features','labels'):
            paths[row[kind]['path']]=row[kind]['sha256']
    total=sum(Path(p).stat().st_size for p in paths);done=0
    monitor.update(total=total,unit='bytes',phase='SHA-256 audio/JAMS/features/labels')
    for path,expected in paths.items():
        stop_check(monitor)
        if sha256(path)!=expected:
            raise ValueError('GuitarSet source SHA-256 changed: '+path)
        done+=Path(path).stat().st_size
        monitor.update(completed=done,current_file=path)
    return paths


def composition_audit(root,records):
    def normalized(value):
        return ''.join(c for c in unicodedata.normalize('NFKC',value).casefold() if c.isalnum())
    gs=sorted({row['composition_id'] for row in records})
    source=read_json_snapshot(root/'dev'/'experiments'/EXPERIMENTS[0]/'experiment.json')['sources']
    dev=[]
    for split in ('train','val'):
        for row in source[split]:
            metadata=read_json_snapshot(row['annotation']['path']).get('file_metadata',{})
            dev.extend([Path(row['annotation']['path']).stem,metadata.get('title','')])
    matched=sorted(set(map(normalized,gs)) & {normalized(s) for s in dev if s})
    return dict(guitarset_titles=gs,normalized_exact_matches=matched,dev_splits_checked=['train','val'],
                musical_independence_proven=False,
                limitation='GuitarSet titles are exercise IDs; lack of exact names does not establish different musical material. No Test annotation/audio opened.')


def guitarset_evaluate(config,parent,attempt_id=None):
    root=Path(config['root']);attempt=attempt_id or time.strftime('external_%Y%m%d-%H%M%S')
    if Path(attempt).name!=attempt or attempt in ('.','..'):
        raise ValueError('Unsafe evaluation attempt id')
    folder=root/'guitarset'/'evaluations'/attempt;folder.mkdir(parents=True,exist_ok=True)
    prepared=root/'guitarset'/'prepared_precision_v2';manifest=read_json_snapshot(prepared/'manifest.json')
    if not manifest['complete'] or manifest['splits_assigned'] or len(manifest['records'])!=357 or manifest['total_frames']!=680553 or len(manifest['rejected'])!=3:
        raise ValueError('Expected approved unsplit GuitarSet subset')
    records=sorted(manifest['records'],key=lambda r:str(r['annotation_path']))
    with waiting_workflow_lease(root,'guitarset_evaluate',parent):
        require_space(root,reserve_gib=config.get('reserve_gib',100));seed_all(42)
        directory=parent.directory/attempt/'verify'
        with Monitor(directory,'guitarset_eval_check') as child,stage_logs(directory):
            own=child.stopping;child.stopping=lambda:own() or parent.stopping()
            hashes=verified_sources(root,manifest,child)
        variants=[]
        for name in MODEL_ORDER:
            for j,experiment in enumerate(EXPERIMENTS):
                base=root/'dev'/'experiments'/experiment;report=read_json_snapshot(base/'report.json');metadata=read_json_snapshot(base/'experiment.json')
                row=next(r for r in report['reports'] if r['model']==name)
                if not report['complete'] or not row['complete'] or len(row['history'])!=5:
                    raise ValueError('A source training experiment is incomplete')
                path=base/name/'best_checkpoint.pt'
                variants.append(dict(id=name+('_wd' if j else '_lr'),model=name,regime='LR=0.0003'+(' WD=0.0001' if j else ''),
                                     checkpoint=str(path),sha256=sha256(path),signatures=metadata['signatures'],
                                     dev_f1=row['best']['active_f1'],epoch=row['best_epoch']))
        code={name:sha256(Path(__file__).parent/name) for name in
              ('guitarset_evaluation.py','guitarset_evaluation_report.py','models.py','dataset.py','audio_utils.py',
               'train_utils.py','visualizer.py','dev_diagnostics.py','dev_audio_examples.py','workflow_lock.py')}
        identity=dict(settings=SETTINGS,sources=hashes,manifest=sha256(prepared/'manifest.json'),variants=variants,code=code)
        identity_path=folder/'identity.json'
        if identity_path.exists() and read_json_snapshot(identity_path)!=identity:
            raise ValueError('Evaluation code/settings/sources/checkpoints changed; use a new attempt id')
        atomic_json_save(identity,identity_path);token=fingerprint(identity)
        groups=sorted({r['composition_id'] for r in records})
        draws=np.random.default_rng(42).integers(0,len(groups),size=(1000,len(groups)))
        atomic_json_save(dict(groups=groups,draws=draws.tolist(),seed=42),folder/'bootstrap_draws.json')
        data=GuitarDataset([dict(audio_path=r['audio_path'],labels_path=r['labels_path'],group_id=r['group_id']) for r in records],
                          manifest['cache_dir'],context_frames=1,split=None,config=AudioConfig(**manifest['audio_config']),
                          lru_size=8,lru_bytes=2*2**30,reuse_validation=True)
        if len(data)!=manifest['total_frames']:
            raise ValueError('GuitarSet total length differs from approved manifest')
        for i,record in enumerate(data.records):
            payload=data._read_labels(record)
            if (payload.get('source_format')!='guitarset_note_midi' or payload.get('tuning')!=[40,45,50,55,59,64]
                or payload.get('pitch_rounding')!='floor(pitch+0.5)' or len(payload['labels'])!=records[i]['frames']):
                raise ValueError('GuitarSet label format/tuning/grid mismatch')
        fixed=fixed_examples(data,records);atomic_json_save(fixed,folder/'fixed_examples.json')
        audit=composition_audit(root,records);atomic_json_save(audit,folder/'composition_audit.json')
        results=[];examples={};total=8*manifest['total_frames'];parent.update(total=total,unit='frames',phase='External GuitarSet inference')
        try:
            for number,variant in enumerate(variants):
                stop_check(parent)
                directory=parent.directory/attempt/variant['id'];target=folder/variant['id']
                with Monitor(directory,'guitarset_eval_model',model=variant['model'],chunk=variant['regime']) as child,stage_logs(directory):
                    own=child.stopping;child.stopping=lambda:own() or parent.stopping()
                    model,state=checkpoint_model(variant['checkpoint'],variant['model'],variant['signatures'])
                    if state['epoch']!=variant['epoch'] or state['history'][-1]['validation']['active_f1']!=variant['dev_f1']:
                        raise ValueError('Best checkpoint differs from Dev selection')
                    torch.cuda.reset_peak_memory_stats()
                    def progress(done):
                        parent.update(completed=number*manifest['total_frames']+done,total=total,unit='frames',
                                      model=variant['model'],current_file=variant['regime'],phase='External inference')
                    variant_token=fingerprint(dict(evaluation=token,variant=variant['id'],checkpoint=variant['sha256']))
                    result=evaluate_variant(model,data,records,target,variant_token,child,groups,draws,parent_update=progress)
                    examples[variant['id']]=export_examples(model,data,records,fixed,result,target/'examples',variant_token,child,'cuda')
                    if sha256(variant['checkpoint'])!=variant['sha256']:
                        raise ValueError('Checkpoint modified by evaluation')
                    model.cpu();del model,state;torch.cuda.empty_cache()
                results.append(dict(variant=variant,metrics=result))
                atomic_json_save(dict(complete=False,variants=results),folder/'progress.json')
            data.assert_unchanged()
            parent.update(phase='Final read-only integrity audit')
            for path,expected in hashes.items():
                stop_check(parent)
                if sha256(path)!=expected:
                    raise ValueError('Source content changed during evaluation')
            if sha256(prepared/'manifest.json')!=identity['manifest'] or any(sha256(v['checkpoint'])!=v['sha256'] for v in variants):
                raise ValueError('Manifest/checkpoints changed during evaluation')
            if any(sha256(Path(__file__).parent/name)!=value for name,value in code.items()):
                raise ValueError('Evaluation code changed while running')
            result=dict(complete=False,variants=results,frames=manifest['total_frames'],tracks=357,quarantined=3,
                        fixed_examples=fixed,composition_audit=audit,test_used=False,training=False,
                        guitarset_exposed=True,checkpoints_unchanged=True)
            atomic_json_save(result,folder/'report.json')
            parent.update(phase='CPU report and actual examples')
            from guitarset_evaluation_report import evaluation_report
            evaluation_report(folder,result,examples)
            result['complete']=True;atomic_json_save(result,folder/'report.json')
            parent.update(completed=total,total=total,last_success=str(folder/'REPORT.pdf'))
            from dev_training import project_event
            project_event(f'GuitarSet external evaluation {attempt} completed: eight frozen variants, 357 tracks; no training or SynthTab Test. PDF visual review pending.')
        finally:
            data._lru.clear()
