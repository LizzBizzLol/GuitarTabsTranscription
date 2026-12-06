"""Stable first-error selection and raw audio evidence; no aggregate re-evaluation."""
from pathlib import Path
import math
import time

import soundfile as sf
import numpy as np
import torch

from audio_utils import atomic_json_save, file_identity
from dev_diagnostics import read_only_eval, checkpoint_model
from experiment_runner import MODEL_ORDER, chunk_datasets, stage_logs, seed_all
from packed_dataset import sha256
from process_monitor import Monitor, read_json_snapshot
from profile_workflow import memory_sample
from workflow_lock import waiting_workflow_lease


def first_errors(targets, predictions):
    masks = dict(missed=(targets != 25) & (predictions == 25),
                 false=(targets == 25) & (predictions != 25),
                 wrong=(targets != 25) & (predictions != 25) & (targets != predictions))
    return {kind: tuple(map(int, torch.nonzero(mask)[0])) if mask.any() else None for kind, mask in masks.items()}


def export_clip(record, features, labels, frame, folder, key):
    info = sf.info(record.audio_path)
    center = frame * .016
    start = max(0, math.floor((center - .5) * info.samplerate))
    stop = min(info.frames, math.ceil((center + .5) * info.samplerate))
    audio, rate = sf.read(record.audio_path, start=start, stop=stop, dtype='float32', always_2d=True)
    if not np.isfinite(audio).all() or not len(audio):
        raise ValueError('Invalid audio excerpt')
    path = folder/(key+'.wav')
    sf.write(path,audio,rate,subtype='PCM_16')
    lo,hi=max(0,frame-31),min(len(labels),frame+32)
    return dict(audio_path=str(path), source_audio=record.audio_path, group=record.group_id,
                center_frame=frame, center_seconds=center, clip_start_sample=start, clip_stop_sample=stop,
                sample_rate=rate, pcm_export='PCM16 for playback; source untouched',
                frames=list(range(lo,hi)), times=[i*.016 for i in range(lo,hi)],
                features=features[lo:hi].tolist(), targets=labels[lo:hi].tolist(),
                amplitude_times=(np.arange(start,stop,16)/rate).tolist(),
                amplitude=audio[::16].mean(1).tolist(), predictions={})


def dev_error_examples(config, parent, attempt_id=None):
    root=Path(config['root']);attempt=attempt_id or time.strftime('%Y%m%d-%H%M%S')
    if Path(attempt).name != attempt or attempt in ('.','..'):
        raise ValueError('Invalid attempt id')
    folder=root/'dev'/'error_examples'/attempt;folder.mkdir(parents=True,exist_ok=True)
    base=root/'dev'/'experiments'/'dev_fp32_seed42_20261012'
    reference=read_json_snapshot(base/'experiment.json')
    with waiting_workflow_lease(root,'dev_error_examples',parent):
        seed_all(42)
        data=chunk_datasets(config['chunks'][0],config,include_test=False)['val']
        if data.checkpoint_signature != reference['signatures']['val']:
            raise ValueError('Dev Val changed')
        checkpoints={name:sha256(base/name/'best_checkpoint.pt') for name in MODEL_ORDER}
        identity=dict(source_signature=data.checkpoint_signature, checkpoints=checkpoints,
                      examples=file_identity(config['artifact_examples']), code=sha256(Path(__file__)))
        identity_path=folder/'identity.json'
        if identity_path.exists() and read_json_snapshot(identity_path) != identity:
            raise ValueError('Error-example sources/code changed; use a new attempt id')
        atomic_json_save(identity,identity_path)
        fixed=read_json_snapshot(config['artifact_examples'])
        records={str(Path(r.audio_path).resolve()):(i,r) for i,r in enumerate(data.records)}
        cases=[]
        for index,item in enumerate(fixed):
            track,record=records[str(Path(item['audio_path']).resolve())]
            if item.get('split')!='val':
                raise ValueError('Only Val examples allowed')
            features,labels=data._load_track(track)
            cases.append(export_clip(record,features,labels,item['frame'],folder,f'fixed_{index}'))
        for ordinal,name in enumerate(MODEL_ORDER):
            directory=parent.directory/attempt/name
            with Monitor(directory,'dev_diagnostic_task',model=name,phase='Find first errors') as child,stage_logs(directory):
                stop=child.stopping;child.stopping=lambda:parent.stopping() or stop()
                model,_=checkpoint_model(base/name/'best_checkpoint.pt',name,reference['signatures'])
                model.to(config['device'])
                found={k:None for k in ('missed','false','wrong')}
                done=0
                with read_only_eval(model):
                    for track,record in sorted(enumerate(data.records),key=lambda r:r[1].audio_path):
                        features,labels=data._load_track(track)
                        for start in range(0,len(labels),256):
                            if child.stopping():
                                raise InterruptedError('Stopped selecting error evidence')
                            targets=labels[start:start+256]
                            predictions=model(features[start:start+256,None].to(config['device'])).argmax(-1).cpu()
                            choices=first_errors(targets,predictions)
                            for kind,position in choices.items():
                                if found[kind] is None and position is not None:
                                    offset,string=position
                                    key=f'{name}_{kind}'
                                    case=export_clip(record,features,labels,start+offset,folder,key)
                                    case.update(error_kind=kind, selected_by=name,string=6-string)
                                    cases.append(case);found[kind]=key
                            done+=len(targets)
                            memory=memory_sample()
                            if memory['ram_bytes']>6*2**30:
                                raise MemoryError('Audio evidence exceeds 6 GiB RAM budget')
                            child.update(completed=done,total=len(data),unit='frames',current_file=record.audio_path,
                                         ram_bytes=memory['ram_bytes'],gpu_memory_bytes=memory['gpu_peak_bytes'],
                                         free_gpu_bytes=memory['gpu_free_bytes'])
                            if all(found.values()):
                                break
                        if all(found.values()):
                            break
                    # Every case includes all four frozen best-model predictions.
                    for case in cases:
                        f=torch.tensor(case['features'],dtype=torch.float32)[:,None].to(config['device'])
                        case['predictions'][name]=model(f).argmax(-1).cpu().tolist()
                atomic_json_save(found,folder/(name+'_selection.json'))
            parent.update(total=4,completed=ordinal+1,unit='stages',model=name)
        # Cases discovered by later models also need earlier models' predictions.
        for name in MODEL_ORDER:
            model,_=checkpoint_model(base/name/'best_checkpoint.pt',name,reference['signatures'])
            model.to(config['device'])
            with read_only_eval(model):
                for case in cases:
                    if name not in case['predictions']:
                        if parent.stopping():
                            raise InterruptedError('Stopped exporting predictions')
                        f=torch.tensor(case['features'],dtype=torch.float32)[:,None].to(config['device'])
                        case['predictions'][name]=model(f).argmax(-1).cpu().tolist()
        data.assert_unchanged()
        if any(sha256(base/name/'best_checkpoint.pt')!=digest for name,digest in checkpoints.items()):
            raise ValueError('Reference weights changed')
        atomic_json_save(cases,folder/'examples.json')
        from next_stage_report import audio_report
        audio_report(folder,cases)
        atomic_json_save(dict(complete=True,cases=len(cases),test_used=False,trained=False,
                             report=str(folder/'REPORT.pdf'),identity=identity),folder/'result.json')
        from dev_training import project_event
        project_event(f'Dev audio/error evidence {attempt}: {len(cases)} clips; no training or Test.')
