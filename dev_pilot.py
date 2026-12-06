"""Isolated, bounded Dev pilot. Never starts the main queue or opens Test."""
from __future__ import annotations

import bisect
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset

import models
from audio_utils import atomic_json_save, file_identity
from experiment_runner import MODEL_ORDER, chunk_datasets, seed_all, stage_logs
from packed_dataset import PackedDataset, prepare_packed
from process_monitor import Monitor, require_space
from profile_workflow import memory_sample
from training_artifacts import EpochArtifacts, fixed_validation_samples, compare_histories
from train_utils import train_model


class FrameSelection(Dataset):
    def __init__(self, source, indices):
        self.source = source
        self.indices = tuple(indices)
        if not self.indices or any(type(i) is not int or not 0 <= i < len(source) for i in self.indices):
            raise ValueError('Nonempty valid frame indices required')
        self.split = source.split
        original = source.source if isinstance(source, PackedDataset) else source
        self.group_ids = frozenset(original.records[bisect.bisect_right(original._offsets, i)-1].group_id for i in self.indices)
        self.checkpoint_signature = hashlib.sha256(json.dumps([source.checkpoint_signature,self.indices]).encode()).hexdigest()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.source[self.indices[index]]

    def __getitems__(self, indices):
        translated = [self.indices[i] for i in indices]
        batch = getattr(self.source,'__getitems__',None)
        return batch(translated) if batch else [self.source[i] for i in translated]

    def assert_unchanged(self):
        self.source.assert_unchanged()


def select_frames(source, count, seed):
    if len(source) < count:
        raise ValueError(f'Dev split has fewer than {count} frames')
    return torch.randperm(len(source),generator=torch.Generator().manual_seed(seed))[:count].tolist()


def verify_examples(original, packed, indices, monitor):
    monitor.update(total=len(indices),completed=0,unit='frames')
    for start in range(0,len(indices),256):
        if monitor.stopping():
            raise InterruptedError('Dev pilot stopped')
        selected = indices[start:start+256]
        expected = original.get_batch(selected)
        actual = packed.__getitems__(selected)
        if any(not torch.equal(a,b) for pair,other in zip(expected,actual) for a,b in zip(pair,other)):
            raise ValueError('Packed Dev examples differ from source')
        monitor.update(completed=start+len(selected))


def run_model(name, config, data, examples, directory, monitor, batch_size):
    began = time.perf_counter()
    seed_all(42)
    device = config['device']
    if device == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = getattr(models,name)().to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    initialization = time.perf_counter()-began
    directory.mkdir(parents=True,exist_ok=True)
    batches = math.ceil(len(data['train'])/batch_size)
    monitor.update(total=batches,completed=0,unit='steps')
    artifacts = EpochArtifacts(directory/'artifacts',model,f'{name} | short Dev pilot',samples=examples,
        cohort=dict(train=data['train'].checkpoint_signature,val=data['val'].checkpoint_signature,batch_size=batch_size,seed=42))
    artifacts.activations(0)
    phases, starts, nested_checkpoint = defaultdict(float),{},[0.]
    steps=[]
    peak_ram = memory_sample()['ram_bytes']
    def phase(name,event):
        if device == 'cuda':
            torch.cuda.synchronize()
        now=time.perf_counter()
        if event=='start':
            starts[name]=now
        else:
            elapsed=now-starts.pop(name)
            phases[name]+=elapsed
            if name=='checkpoint' and 'training' in starts:
                nested_checkpoint[0]+=elapsed
    def batch(epoch,index,step,loss):
        nonlocal peak_ram
        require_space(config['root'],reserve_gib=config.get('reserve_gib',100))
        sample=memory_sample()
        peak_ram=max(peak_ram,sample['ram_bytes'])
        steps.append(dict(step=step,batch=index+1,loss=loss))
        atomic_json_save(steps,directory/'step_loss.json')
        monitor.update(completed=index+1,epoch=epoch+1,batch=index+1,loss=loss,phase='training',
                       gpu_memory_bytes=torch.cuda.memory_allocated() if device=='cuda' else 0,
                       ram_bytes=sample['ram_bytes'],last_success=f'optimizer step {step}')
    def checkpoint(path,step):
        monitor.update(last_checkpoint_at=time.time(),checkpoint=path)
        monitor.event('checkpoint',path=path,step=step)
    def epoch(item):
        monitor.update(validation=item['validation'])
        monitor.event('epoch',**item)
        artifacts(item)
    def validation(done,total):
        monitor.update(phase='validation',validation_completed=done,validation_total=total)
    options=dict(num_epochs=1,checkpoint_dir=directory,batch_size=batch_size,device=device,seed=42,
                 silence_weight=.1,checkpoint_every_steps=1000,checkpoint_every_seconds=300,
                 on_batch=batch,on_checkpoint=checkpoint,on_epoch=epoch,on_validation=validation,on_phase=phase)
    train_model(model,optimizer,data['train'],data['val'],should_stop=lambda:True,**options)
    saved=torch.load(directory/'last_checkpoint.pt',weights_only=True,map_location='cpu')
    if saved['global_step']!=1 or saved['next_batch']!=1:
        raise ValueError('Pilot did not stop at the first saved step')
    monitor.event('saved_step_stop_resume',step=1)
    if monitor.stopping():
        raise InterruptedError('Dev pilot stopped after saved step')
    history=train_model(model,optimizer,data['train'],data['val'],should_stop=monitor.stopping,**options)
    if len(history)!=1:
        raise InterruptedError('Dev pilot stopped; checkpoint saved')
    saved=torch.load(directory/'last_checkpoint.pt',weights_only=True,map_location='cpu')
    from benchmark_workflow import digest
    before=digest([model.state_dict(),optimizer.state_dict(),saved['history'],saved['global_step']])
    restored=train_model(model,optimizer,data['train'],data['val'],should_stop=monitor.stopping,**options)
    if restored!=history or before!=digest([model.state_dict(),optimizer.state_dict(),restored,saved['global_step']]):
        raise ValueError('Completed-budget restore changed pilot state')
    fig,ax=plt.subplots(figsize=(9,3),layout='constrained')
    ax.plot([s['step'] for s in steps],[s['loss'] for s in steps])
    ax.set(title=f'{name} | short Dev pilot',xlabel='Optimizer step',ylabel='Train batch loss')
    fig.savefig(directory/'artifacts'/'step_loss.png',dpi=150)
    plt.close(fig)
    final_memory=memory_sample()
    training=max(0,phases['training']-nested_checkpoint[0])
    result=dict(model=name,batch_size=batch_size,initialization_seconds=initialization,
                training_seconds=training,validation_seconds=phases['validation'],
                checkpoint_seconds=phases['checkpoint'],total_seconds=time.perf_counter()-began,
                frames_per_second=len(data['train'])/training,peak_ram_bytes=peak_ram,
                peak_gpu_bytes=final_memory['gpu_peak_bytes'],validation=history[0]['validation'],
                history=history,global_step=saved['global_step'],resume_verified=True,
                completed_restore_verified=True,checkpoint=str(directory/'last_checkpoint.pt'))
    atomic_json_save(result,directory/'result.json')
    monitor.update(completed=batches,phase='training',last_success='Pilot and resume verified')
    return result


def dev_pilot(config, monitor):
    root=Path(config['root'])
    chunk=config['chunks'][0]
    if len(config['chunks'])!=1 or chunk['id']!='synthtab_dev':
        raise ValueError('dev_pilot requires the isolated SynthTab Dev configuration')
    if config['device']=='cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    attempt=str(time.time_ns())
    folder=root/'dev'/'pilots'/attempt
    folder.mkdir(parents=True,exist_ok=True)
    atomic_json_save(config,folder/'config.json')
    monitor.update(total=7,completed=0,unit='stages',attempt=attempt)
    started=time.perf_counter()
    source=chunk_datasets(chunk,config)
    initialization=time.perf_counter()-started
    packed={}
    manifests={}
    packing_started=time.perf_counter()
    for number,split in enumerate(('train','val')):
        directory=monitor.directory/attempt/f'packing_{split}'
        directory.mkdir(parents=True,exist_ok=True)
        with stage_logs(directory),Monitor(directory,'dev_packing',chunk=split) as child:
            child.stopping=lambda: monitor.stopping() or (directory/'stop.request').exists()
            manifests[split]=prepare_packed(source[split],root/'dev'/'packed'/split,child,reserve_gib=config.get('reserve_gib',100))
        packed[split]=PackedDataset(source[split],manifests[split])
        monitor.update(completed=number+1,last_success=f'packed {split}')
    packing_seconds=time.perf_counter()-packing_started
    indices={split:select_frames(source[split],count,seed) for split,count,seed in [('train',32768,42),('val',8192,43)]}
    data={split:FrameSelection(packed[split],indices[split]) for split in packed}
    if data['train'].group_ids & data['val'].group_ids:
        raise ValueError('Dev group leakage')
    atomic_json_save(dict(indices=indices,signatures={s:d.checkpoint_signature for s,d in data.items()},
                         groups={s:sorted(d.group_ids) for s,d in data.items()},manifest=file_identity(chunk['manifest'])),folder/'selection.json')
    directory=monitor.directory/attempt/'equivalence'
    directory.mkdir(parents=True,exist_ok=True)
    with stage_logs(directory),Monitor(directory,'dev_equivalence',chunk='Train/Val') as child:
        child.stopping=monitor.stopping
        for split in ('train','val'):
            verify_examples(source[split],packed[split],indices[split],child)
    monitor.update(completed=3,last_success='Exact packed examples verified')
    examples=fixed_validation_samples(source['val'],config['artifact_examples'])
    reports=[]
    batch_size=256
    while True:
        try:
            for name in MODEL_ORDER:
                if monitor.stopping():
                    raise InterruptedError('Dev pilot stopped')
                directory=folder/f'batch_{batch_size}'/name
                child_directory=monitor.directory/attempt/f'{batch_size}_{name}'
                child_directory.mkdir(parents=True,exist_ok=True)
                with stage_logs(child_directory),Monitor(child_directory,'dev_pilot_model',model=name,chunk='SynthTab Dev') as child:
                    child.stopping=lambda: monitor.stopping() or (child_directory/'stop.request').exists()
                    reports.append(run_model(name,config,data,examples,directory,child,batch_size))
                atomic_json_save(dict(attempt=attempt,complete=False,batch_size=batch_size,reports=reports),folder/'report.json')
                monitor.update(completed=3+len(reports),last_success=name)
            break
        except torch.cuda.OutOfMemoryError:
            if batch_size==1:
                raise
            batch_size//=2
            reports=[]
            torch.cuda.empty_cache()
            monitor.event('pilot_retry_oom',batch_size=batch_size)
            monitor.update(completed=3)
    for report in reports:
        report['estimated_train_5_epochs_seconds']=5*len(source['train'])/report['frames_per_second']
        report['estimated_val_5_epochs_seconds']=5*len(source['val'])*report['validation_seconds']/len(data['val'])
    compare_histories(folder/f'batch_{batch_size}',dict(train=data['train'].checkpoint_signature,
        val=data['val'].checkpoint_signature,batch_size=batch_size,seed=42),pattern='*/artifacts/curves.json')
    result=dict(attempt=attempt,complete=True,batch_size=batch_size,reports=reports,
                dataset_initialization_seconds=initialization,packing_seconds=packing_seconds,manifest=str(chunk['manifest']),
                selection=str(folder/'selection.json'),
                forecast_caveat='Small frame subset; cache residency differs. Val/checkpoint/artifacts separate; not a guaranteed wall time.')
    atomic_json_save(result,folder/'report.json')
    atomic_json_save(result,root/'dev'/'pilot_result.json')
    (folder/'INDEX.md').write_text('''# Short Dev pilot artifacts

Sources: report.json, selection.json, config.json and each model/result.json.
batch_*/model_comparison.png compares actual epoch metrics for all four models.
Each model/artifacts contains learning_curves.png (source curves.json),
step_loss.png (source ../step_loss.json), and features_epoch_000/001_sample_*.png.
Feature maps use identical sounding Val examples before/after the short pass;
example_*.json contains their metadata. They are not proven tonic/overtone
detectors. One epoch provides one measured point, not an inferred curve.
Pilot F1 is not a final quality ranking. Test and main training were not run.
''',encoding='utf-8')
    table='\n'.join(f"| {r['model']} | {r['frames_per_second']:.1f} | {r['validation']['active_f1']:.4f} | {r['estimated_train_5_epochs_seconds']/3600:.2f} | {r['estimated_val_5_epochs_seconds']/3600:.2f} |" for r in reports)
    resources='\n'.join(f"| {r['model']} | {r['initialization_seconds']:.3f} | {r['training_seconds']:.3f} | {r['validation_seconds']:.3f} | {r['checkpoint_seconds']:.3f} | {r['peak_ram_bytes']/2**30:.2f} | {r['peak_gpu_bytes']/2**20:.0f} |" for r in reports)
    (folder/'REPORT.md').write_text(f'''# Короткий Dev-пилот

Четыре модели, FP32, batch {batch_size}, seed 42, Adam 0.001.
32768 кадров из полного Train и 8192 из полного Val. Test не использован.
Все модели проверены на остановке после первого шага, resume и восстановлении
завершенного бюджета. Пилотные веса не переносить в основной эксперимент.

| Модель | Кадров/с | Val active F1 | 5 эпох Train, ч (оценка) | 5 Val, ч (оценка) |
|---|---:|---:|---:|---:|
{table}

Охват групп Train/Val: {len(data['train'].group_ids)}/{len(data['val'].group_ids)}.
Инициализация датасетов: {initialization:.2f} с; упаковка и проверка: {packing_seconds:.2f} с.

| Модель | Init, с | Train, с | Val, с | Checkpoint, с | RAM, ГиБ | Torch VRAM, МиБ |
|---|---:|---:|---:|---:|---:|---:|
{resources}

Torch VRAM учитывает выделенные тензоры, не всю память драйвера.
Checkpoint измерен в пилоте, не экстраполирован на полный эксперимент.
Прогноз предварительный: маленькая выборка и резидентность кэша отличаются.
Checkpoint, инициализация и PNG оплачиваются отдельно; их измерения в report.json.
Метрики пилота не определяют окончательного победителя по качеству.
Графики и карты активаций — в batch_*/<модель>/artifacts; общий график рядом.
Основное обучение не запускалось.
''',encoding='utf-8')
    for dataset in packed.values():
        dataset.close()
    monitor.update(completed=7,last_success=str(folder/'REPORT.md'))
    monitor.event('dev_pilot_complete',attempt=attempt,reports=reports)
