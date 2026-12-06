"""Isolated full Dev training; no Test evaluation or Full checkpoint reuse."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from datetime import datetime

import torch
import models
from audio_utils import atomic_json_save, file_identity
from dev_pilot import FrameSelection, select_frames
from experiment_runner import MODEL_ORDER, chunk_datasets, seed_all, stage_logs
from packed_dataset import PackedDataset
from process_monitor import Monitor, require_space, read_json_snapshot
from profile_workflow import memory_sample
from training_artifacts import EpochArtifacts, compare_histories, fixed_validation_samples
from train_utils import train_model


def code_identity():
    root=Path(__file__).parent
    names=('dev_training.py','models.py','dataset.py','packed_dataset.py','audio_utils.py',
           'train_utils.py','training_artifacts.py','visualizer.py','experiment_runner.py')
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def project_event(message):
    with (Path(__file__).parent/'PROJECT_LOG.md').open('a',encoding='utf-8') as stream:
        stream.write(f'\n- {datetime.now().astimezone().isoformat(timespec="seconds")}: {message}\n')


def validate_pilot(config, source):
    """Legacy pilot admission derives architecture/settings from actual checkpoints."""
    root=Path(config['root'])
    result=read_json_snapshot(root/'dev'/'pilot_result.json')
    if not result.get('complete') or result['batch_size']!=256:
        raise ValueError('A successful compatible batch-256 Dev pilot is required')
    folder=root/'dev'/'pilots'/result['attempt']
    pilot_config=read_json_snapshot(folder/'config.json')
    for key in ('root','seed','device','chunks','group_aliases','artifact_examples','dataset_runtime'):
        if pilot_config.get(key)!=config.get(key):
            raise ValueError(f'Dev pilot configuration changed: {key}; repeat verification')
    selection=read_json_snapshot(folder/'selection.json')
    if selection['manifest']!=file_identity(config['chunks'][0]['manifest']):
        raise ValueError('Dev pilot manifest changed')
    if [r['model'] for r in result['reports']]!=list(MODEL_ORDER):
        raise ValueError('Dev pilot model sequence is incomplete')
    for split,count,seed in (('train',32768,42),('val',8192,43)):
        indices=select_frames(source[split],count,seed)
        selected=FrameSelection(source[split],indices)
        if indices!=selection['indices'][split] or selected.checkpoint_signature!=selection['signatures'][split]:
            raise ValueError(f'Dev pilot {split} signature changed')
    for report in result['reports']:
        saved=torch.load(report['checkpoint'],map_location='cpu',weights_only=True)
        architecture=getattr(models,report['model'])()
        expected_optimizer=torch.optim.Adam(architecture.parameters(),lr=.001)
        expected_groups=[{k:v for k,v in group.items() if k!='params'} for group in expected_optimizer.param_groups]
        old=saved['training_config']
        if (not report.get('resume_verified') or not report.get('completed_restore_verified') or
            saved['epoch']!=1 or saved['next_batch']!=0 or len(saved['history'])!=1 or
            old['model']!=repr(architecture) or old['batch_size']!=256 or
            old['seed']!=42 or old['silence_weight']!=.1 or old['device']!=config['device'] or
            old['optimizer']!='torch.optim.adam.Adam' or old['optimizer_config']!=expected_groups):
            raise ValueError('Dev pilot architecture/settings incompatible; repeat verification')
        architecture.load_state_dict(saved['model_state_dict'],strict=True)
    return result


def reconcile_steps(path, state):
    """Discard crash-only tail; recover the committed measured loss if needed."""
    rows=[]
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                row=json.loads(line)
            except json.JSONDecodeError:
                break
            if row['step']<=state['global_step']:
                rows.append(row)
    if state['global_step'] and (not rows or rows[-1]['step']<state['global_step']):
        rows.append(dict(step=state['global_step'],epoch=state['epoch']+1,
                         batch=state['next_batch'],loss=state['current_loss'],source='checkpoint'))
    with path.open('w',encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row)+'\n')
    return rows


def train_one(config, data, examples, folder, name, monitor, cohort, pilot, parent_update):
    from training_artifacts import plt
    started=time.perf_counter()
    seed_all(42)
    device=config['device']
    if device=='cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model=getattr(models,name)().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    init_seconds=time.perf_counter()-started
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'last_checkpoint.pt'
    if not path.exists() and ((folder/'runtime.json').exists() or (folder/'result.json').exists()):
        raise ValueError('Existing training state lost its checkpoint; refusing fresh initialization')
    try:
        saved=torch.load(path,map_location='cpu',weights_only=True) if path.exists() else None
    except Exception as error:
        raise ValueError(f'Cannot read Dev checkpoint {path}: {error}') from error
    steps_path=folder/'step_loss.jsonl'
    reconcile_steps(steps_path,saved or dict(global_step=0))
    runtime_path=folder/'runtime.json'
    runtime=read_json_snapshot(runtime_path) if runtime_path.exists() else dict(phases={},peak_ram_bytes=0,peak_gpu_bytes=0,initialization_seconds=0)
    runtime['initialization_seconds']+=init_seconds
    phases=runtime['phases']
    active={}
    batches=math.ceil(len(data['train'])/256)
    completed_epoch=saved['epoch'] if saved else 0
    cursor=saved['next_batch'] if saved else 0
    monitor.update(total=5*len(data['train']),completed=completed_epoch*len(data['train'])+min(cursor*256,len(data['train'])),
                   unit='frames',epoch=completed_epoch+1,batch=cursor,total_batches=batches,phase='initialization')
    artifacts=EpochArtifacts(folder/'artifacts',model,f'{name} | full Dev training',samples=examples,
                             history=saved['history'] if saved else (),cohort=cohort)
    if not saved:
        artifacts.activations(0)
    def synchronize():
        if device=='cuda':
            torch.cuda.synchronize()
    def snapshot():
        now=time.perf_counter()
        copy=dict(runtime,phases=dict(phases))
        for key,start in active.items():
            copy['phases'][key]=copy['phases'].get(key,0)+now-start
        atomic_json_save(copy,runtime_path)
    def phase(key,event):
        synchronize()
        now=time.perf_counter()
        if event=='start':
            active[key]=now
            if key=='validation':
                monitor.update(phase='validation',validation_completed=0,validation_total=len(data['val']))
        else:
            elapsed=now-active.pop(key)
            phases[key]=phases.get(key,0)+elapsed
            if key=='checkpoint' and 'training' in active:
                active['training']+=elapsed
    def checkpoint(destination,step):
        monitor.update(last_checkpoint_at=time.time(),checkpoint=destination)
        monitor.event('checkpoint',path=destination,step=step)
        snapshot()
    def batch(epoch,index,step,loss):
        require_space(config['root'],reserve_gib=config.get('reserve_gib',100))
        with steps_path.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(epoch=epoch+1,batch=index+1,step=step,loss=loss))+'\n')
        sample=memory_sample()
        runtime['peak_ram_bytes']=max(runtime['peak_ram_bytes'],sample['ram_bytes'])
        runtime['peak_gpu_bytes']=max(runtime['peak_gpu_bytes'],sample['gpu_peak_bytes'])
        done=epoch*len(data['train'])+min((index+1)*256,len(data['train']))
        elapsed=phases.get('training',0)+(time.perf_counter()-active['training'])
        # Lifetime speed combines committed progress with accumulated phase timings.
        speed=done/elapsed if elapsed>0 else pilot['frames_per_second']
        remaining=(len(data['train'])-min((index+1)*256,len(data['train'])))/speed
        monitor.update(completed=done,epoch=epoch+1,batch=index+1,loss=loss,phase='training',
                       epoch_eta_seconds=remaining,ram_bytes=sample['ram_bytes'],gpu_memory_bytes=sample['gpu_peak_bytes'],
                       free_gpu_bytes=sample['gpu_free_bytes'],last_success=f'optimizer step {step}')
        parent_update(name,done,speed)
    def validation(done,total):
        monitor.update(validation_completed=done,validation_total=total,
                       epoch_eta_seconds=(total-done)*pilot['validation_seconds']/8192)
    def export(item):
        begin=time.perf_counter()
        artifacts(item)
        compare_histories(folder.parent,cohort,pattern='*/artifacts/curves.json')
        rows=[json.loads(line) for line in steps_path.read_text(encoding='utf-8').splitlines()]
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
        ax.plot([r['step'] for r in rows],[r['loss'] for r in rows],linewidth=.7)
        ax.set(title=f'{name} | full Dev training',xlabel='Optimizer step',ylabel='Train batch loss')
        fig.savefig(folder/'artifacts'/'step_loss.png',dpi=150)
        plt.close(fig)
        phases['export']=phases.get('export',0)+time.perf_counter()-begin
        pilot['validation_seconds']=phases.get('validation',0)/(item['epoch']+1)*8192/len(data['val'])
        snapshot()
        monitor.update(validation=item['validation'],last_success=f"epoch {item['epoch']+1} completed")
        monitor.event('epoch',**item)
        project_event(f"Dev {name}: epoch {item['epoch']+1}/5; Val active F1 {item['validation']['active_f1']:.4f}.")
        atomic_json_save(dict(model=name,complete=False,history=artifacts.history,runtime=runtime),folder/'result.json')
    def maps_missing(epoch):
        return any(not (folder/'artifacts'/f'features_epoch_{epoch:03d}_sample_{i:02d}.png').exists()
                   for i in range(len(examples)))
    if saved and saved['epoch']>0 and saved['next_batch']==0 and maps_missing(saved['epoch']):
        model.load_state_dict(saved['model_state_dict'],strict=True)
        export(saved['history'][-1])
    try:
        history=train_model(model,optimizer,data['train'],data['val'],num_epochs=5,batch_size=256,
            checkpoint_dir=folder,device=device,seed=42,silence_weight=.1,
            checkpoint_every_steps=1000,checkpoint_every_seconds=300,should_stop=monitor.stopping,
            on_batch=batch,on_checkpoint=checkpoint,on_epoch=export,on_validation=validation,on_phase=phase)
    finally:
        snapshot()
    if len(history)!=5:
        raise InterruptedError('Dev training stopped; committed checkpoint retained')
    # Repair an interrupted post-checkpoint export only for the current, genuinely saved model.
    if maps_missing(5):
        export(history[-1])
    best=torch.load(folder/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    result=dict(model=name,complete=True,history=history,last=history[-1]['validation'],
                best=best['history'][-1]['validation'],best_epoch=best['epoch'],runtime=runtime,
                checkpoint=str(path),best_checkpoint=str(folder/'best_checkpoint.pt'))
    atomic_json_save(result,folder/'result.json')
    monitor.update(completed=5*len(data['train']),epoch=5,phase='completed')
    return result


def dev_train(config, monitor, experiment_id):
    if not experiment_id or Path(experiment_id).name!=experiment_id or experiment_id in ('.','..'):
        raise ValueError('A path-safe experiment_id is required')
    if len(config['chunks'])!=1 or config['chunks'][0]['id']!='synthtab_dev' or config['epochs']!=5:
        raise ValueError('Isolated five-epoch Dev configuration required')
    root=Path(config['root'])
    require_space(root,reserve_gib=config.get('reserve_gib',100))
    initialized=time.perf_counter()
    source=chunk_datasets(config['chunks'][0],config)
    pilot=validate_pilot(config,source)
    data={s:PackedDataset(source[s],root/'dev'/'packed'/s/'manifest.json') for s in ('train','val')}
    dataset_initialization_seconds=time.perf_counter()-initialized
    folder=root/'dev'/'experiments'/experiment_id
    folder.mkdir(parents=True,exist_ok=True)
    identity=dict(config=config,code=code_identity(),signatures={s:d.checkpoint_signature for s,d in data.items()},
                  manifest=file_identity(config['chunks'][0]['manifest']),pilot_attempt=pilot['attempt'],
                  packed_manifests={s:file_identity(d.path) for s,d in data.items()},
                  settings=dict(batch_size=256,lr=.001,silence_weight=.1,fp32=True,epochs=5))
    metadata=folder/'experiment.json'
    if metadata.exists() and read_json_snapshot(metadata)!=identity:
        raise ValueError('Experiment code/config/data changed; do not reuse this experiment_id')
    atomic_json_save(identity,metadata)
    (folder/'INDEX.md').write_text('''# Dev experiment artifacts

experiment.json pins configuration, code, data and admitted pilot.
report.json records completed models; each model/result.json records epoch histories.
Each model/artifacts contains curves.json, learning_curves.png, step_loss.png,
and fixed Val feature maps before training and after each completed epoch.
Step-loss source: model/step_loss.jsonl. Shared graph: model_comparison.png.
Timing/memory: model/runtime.json. Test is not used.
Feature maps are activations, not proven tonic/overtone detectors.
''',encoding='utf-8')
    examples=fixed_validation_samples(source['val'],config['artifact_examples'])
    cohort=dict(experiment_id=experiment_id,signatures=identity['signatures'],settings=identity['settings'])
    reports=[]
    forecasts={r['model']:r['estimated_train_5_epochs_seconds']+r['estimated_val_5_epochs_seconds'] for r in pilot['reports']}
    def parent_update(name,done,speed):
        current=max(0,5*len(data['train'])-done)/speed
        reference=next(r for r in pilot['reports'] if r['model']==name)
        current+=max(0,5-done//len(data['train']))*len(data['val'])*reference['validation_seconds']/8192
        future=sum(forecasts[n] for n in MODEL_ORDER[MODEL_ORDER.index(name)+1:])
        monitor.update(completed=len(reports)*5*len(data['train'])+done,total=20*len(data['train']),unit='frames',last_success=name,
                       model=name,queue_eta_seconds=current+future,eta_source='Measured current model + pilot estimates',
                       measured_speed=speed)
    try:
        for name in MODEL_ORDER:
            if monitor.stopping():
                raise InterruptedError('Dev queue stopped')
            directory=monitor.directory/experiment_id/name
            directory.mkdir(parents=True,exist_ok=True)
            with stage_logs(directory),Monitor(directory,'dev_training_model',model=name,chunk='SynthTab Dev') as child:
                local_stop=child.stopping
                child.stopping=lambda:monitor.stopping() or local_stop()
                report=train_one(config,data,examples,folder/name,name,child,cohort,
                                 next(r for r in pilot['reports'] if r['model']==name),parent_update)
            reports.append(report)
            atomic_json_save(dict(experiment_id=experiment_id,complete=False,reports=reports,
                                 dataset_initialization_seconds=dataset_initialization_seconds),folder/'report.json')
        atomic_json_save(dict(experiment_id=experiment_id,complete=True,reports=reports,
                             dataset_initialization_seconds=dataset_initialization_seconds),folder/'report.json')
        lines=['# Full Dev training','',f'Experiment: {experiment_id}. Five epochs, batch 256, FP32. Test not used.','',
               '| Model | Last Val F1 | Best Val F1 | Best epoch |','|---|---:|---:|---:|']
        lines += [f"| {r['model']} | {r['last']['active_f1']:.4f} | {r['best']['active_f1']:.4f} | {r['best_epoch']} |" for r in reports]
        (folder/'REPORT.md').write_text('\n'.join(lines)+'\n\nFull timing/memory and all epochs: report.json.\n',encoding='utf-8')
        (folder/'INDEX.md').write_text('''# Training artifacts

model_comparison.png: all actual epoch metrics, sourced from each model/artifacts/curves.json.
Each model/artifacts includes learning_curves.png, step_loss.png (../step_loss.jsonl),
and features_epoch_000..005_sample_*.png with example metadata in example_*.json.
Feature maps are activations, not proven tonic/overtone detectors.
report.json includes all epochs, last/best metrics, phase timing and peak memory.
experiment.json pins code, configuration, sources and accepted pilot. Test not used.
''',encoding='utf-8')
        project_event(f'Dev experiment {experiment_id} completed: four models, five epochs each; no Test.')
        monitor.update(completed=20*len(data['train']),total=20*len(data['train']),queue_eta_seconds=0)
        monitor.event('dev_training_complete',experiment_id=experiment_id)
    finally:
        for dataset in data.values():
            dataset.close()
