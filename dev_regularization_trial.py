"""Queued weight-decay control; current LR experiment and its code stay untouched."""
from __future__ import annotations

import math
from pathlib import Path
import time
import json

import torch
import models
from audio_utils import atomic_json_save, file_identity
from dev_training import validate_pilot, reconcile_steps, project_event
from dev_diagnostics import checkpoint_model, evaluate_strings
from experiment_runner import MODEL_ORDER, chunk_datasets, seed_all, stage_logs
from packed_dataset import PackedDataset, sha256, source_identities
from process_monitor import Monitor, require_space, read_json_snapshot, alive
from profile_workflow import memory_sample, tensor_digest
from train_utils import train_model
from training_artifacts import EpochArtifacts, compare_histories, fixed_validation_samples, plt
from workflow_lock import waiting_workflow_lease


def train_regularized_model(config, data, samples, folder, name, monitor, cohort, parent_update=lambda *args: None, expected_initial=None):
    """Only Adam weight decay differs from the completed LR=.0003 reference."""
    lr = config['learning_rate']
    if type(lr) not in (float, int) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('Positive finite learning_rate required')
    wd = config['weight_decay']
    if type(wd) not in (float, int) or not math.isfinite(wd) or wd < 0:
        raise ValueError('Nonnegative finite weight_decay required')
    seed_all(42)
    model = getattr(models, name)()
    initial = tensor_digest(model.state_dict())
    if expected_initial is not None and initial != expected_initial:
        raise ValueError('Initial weights differ from LR reference')
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    init_path = folder/'initialization.json'
    info = dict(seed=42, initial_state_sha256=initial, model=repr(model), learning_rate=lr, weight_decay=wd)
    if init_path.exists() and read_json_snapshot(init_path) != info:
        raise ValueError('Initial weights/settings changed')
    atomic_json_save(info, init_path)
    device = config['device']
    if device == 'cuda':
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    checkpoint = folder/'last_checkpoint.pt'
    if not checkpoint.exists() and (folder/'runtime.json').exists():
        raise ValueError('Existing committed trial lost its checkpoint')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint.exists() else None
    steps = folder/'step_loss.jsonl'
    reconcile_steps(steps, saved or dict(global_step=0))
    runtime_path = folder/'runtime.json'
    runtime = read_json_snapshot(runtime_path) if runtime_path.exists() else dict(phases={}, peak_ram_bytes=0, peak_gpu_bytes=0)
    active, phases = {}, runtime['phases']
    artifacts = EpochArtifacts(folder/'artifacts', model, f'{name} | Dev LR={lr}, WD={wd}',
                              samples=samples, history=saved['history'] if saved else (), cohort=cohort)
    if not saved:
        artifacts.activations(0)
    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()
    def snapshot():
        payload = dict(runtime, phases=dict(phases))
        for key, start in active.items():
            payload['phases'][key] = payload['phases'].get(key, 0) + time.perf_counter() - start
        atomic_json_save(payload, runtime_path)
    def phase(key, event):
        sync()
        if event == 'start':
            active[key] = time.perf_counter()
            monitor.update(phase=key)
        else:
            elapsed = time.perf_counter() - active.pop(key)
            phases[key] = phases.get(key, 0) + elapsed
            if key == 'checkpoint' and 'training' in active:
                active['training'] += elapsed
    def committed(path, step):
        monitor.update(last_checkpoint_at=time.time(), checkpoint=path)
        monitor.event('checkpoint', path=path, step=step)
        snapshot()
    def batch(epoch, index, step, loss):
        require_space(config['root'], reserve_gib=config.get('reserve_gib', 100))
        with steps.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(step=step, epoch=epoch+1, batch=index+1, loss=loss))+'\n')
        if device == 'cuda':
            m = memory_sample()
        else:
            from guitarset_workflow import cpu_memory
            m = dict(ram_bytes=cpu_memory(), gpu_peak_bytes=0, gpu_free_bytes=None)
        if m['ram_bytes'] > 6 * 2**30:
            raise MemoryError('Training process exceeds 6 GiB RAM budget')
        runtime['peak_ram_bytes'] = max(runtime['peak_ram_bytes'], m['ram_bytes'])
        runtime['peak_gpu_bytes'] = max(runtime['peak_gpu_bytes'], m['gpu_peak_bytes'])
        done = epoch * len(data['train']) + min((index+1)*256, len(data['train']))
        seconds = phases.get('training', 0) + time.perf_counter() - active['training']
        speed = done / seconds if seconds > 0 else 0
        monitor.update(completed=done, total=5*len(data['train']), unit='frames', epoch=epoch+1, batch=index+1,
                       total_batches=math.ceil(len(data['train'])/256), loss=loss, phase='training',
                       epoch_eta_seconds=(len(data['train'])-min((index+1)*256,len(data['train'])))/speed if speed else None,
                       ram_bytes=m['ram_bytes'], gpu_memory_bytes=m['gpu_peak_bytes'], free_gpu_bytes=m['gpu_free_bytes'])
        parent_update(name, done, speed)
    def export(item):
        start = time.perf_counter()
        artifacts(item)
        compare_histories(folder.parent, cohort, pattern='*/artifacts/curves.json')
        rows = [json.loads(line) for line in steps.read_text().splitlines()]
        fig, ax = plt.subplots(figsize=(10,4), layout='constrained')
        ax.plot([r['step'] for r in rows], [r['loss'] for r in rows], linewidth=.6)
        ax.set(xlabel='Optimizer step', ylabel='Batch loss', title=f'{name} | LR={lr}, WD={wd}')
        fig.savefig(folder/'artifacts'/'step_loss.png', dpi=150); plt.close(fig)
        phases['export'] = phases.get('export', 0) + time.perf_counter() - start
        snapshot()
        monitor.update(validation=item['validation'], last_success=f"epoch {item['epoch']+1}/5")
        monitor.event('epoch', **item)
        project_event(f"Weight-decay trial {folder.parent.name}: {name} epoch {item['epoch']+1}/5, Val F1={item['validation']['active_f1']:.4f}.")
    if saved and saved['epoch'] and saved['next_batch'] == 0:
        if any(not (folder/'artifacts'/f"features_epoch_{saved['epoch']:03d}_sample_{i:02d}.png").exists() for i in range(len(samples))):
            model.load_state_dict(saved['model_state_dict'], strict=True)
            export(saved['history'][-1])
    try:
        history = train_model(model, optimizer, data['train'], data['val'], num_epochs=5, batch_size=256,
            device=device, seed=42, silence_weight=.1, checkpoint_dir=folder,
            checkpoint_every_steps=config.get('checkpoint_every_steps',1000), checkpoint_every_seconds=300,
            should_stop=monitor.stopping, on_batch=batch, on_epoch=export, on_checkpoint=committed, on_phase=phase,
            on_validation=lambda done,total: monitor.update(validation_completed=done, validation_total=total))
    finally:
        snapshot()
    if len(history) != 5:
        raise InterruptedError('Weight-decay trial stopped; committed step retained')
    best = torch.load(folder/'best_checkpoint.pt', map_location='cpu', weights_only=True)
    result = dict(model=name, complete=True, history=history, last=history[-1]['validation'],
                  best=best['history'][-1]['validation'], best_epoch=best['epoch'], runtime=runtime,
                  checkpoint=str(checkpoint), best_checkpoint=str(folder/'best_checkpoint.pt'),
                  initial_state_sha256=initial, learning_rate=lr, weight_decay=wd)
    atomic_json_save(result, folder/'result.json')
    monitor.update(completed=5*len(data['train']), total=5*len(data['train']), unit='frames', phase='completed')
    return result


def wait_reference(config, parent, path):
    """A stopped/failed/lost prerequisite never silently authorizes the next run."""
    root=Path(config['root'])
    status_path=root/'monitors'/'dev_lr_trial'/'all'/'status.json'
    while True:
        if parent.stopping():
            raise InterruptedError('Stopped waiting for LR reference')
        status=read_json_snapshot(status_path) if status_path.exists() else None
        if status and (status['state'] in ('error','stopped') or
                       status['state'] in ('running','waiting') and not alive(status['pid'])):
            raise RuntimeError('Prerequisite LR queue failed, stopped or disappeared')
        if Path(path).exists() and read_json_snapshot(path).get('complete'):
            report=read_json_snapshot(path)
            if report.get('experiment_id')!=config['prerequisite_experiment']:
                raise ValueError('Unexpected prerequisite report')
            if status is None or status['state']!='completed':
                parent.update(state='waiting',total=0,phase='Waiting for LR report and clean queue completion')
            else:
                parent.update(state='running',total=0,phase='Validate completed LR reference')
                return
        else:
            if status is None or status['state']=='completed':
                raise RuntimeError('Prerequisite queue has no completed report')
            parent.update(state='waiting',total=0,phase='Waiting for current LR training and report',
                          prerequisite=config['prerequisite_experiment'],target_return='2026-10-15T19:00:00+05:00',
                          queue_eta_seconds=status['queue_eta_seconds']+9*3600 if status.get('queue_eta_seconds') is not None else None,
                          eta_source='Current LR estimate + provisional 9-hour weight-decay budget')
        require_space(root,reserve_gib=config.get('reserve_gib',100))
        time.sleep(1)


def dev_regularization_trial(config, parent, experiment_id=None):
    if config.get('learning_rate') != .0003 or config.get('weight_decay') != .0001 or config.get('checkpoint_every_steps',1000) != 1000:
        raise ValueError('Approved trial requires lr=.0003, weight_decay=.0001 and 1000-step checkpoints')
    experiment_id = experiment_id or 'dev_wd0001_seed42_'+time.strftime('%Y%m%d-%H%M%S')
    if Path(experiment_id).name != experiment_id or not experiment_id.startswith('dev_wd0001_seed42_'):
        raise ValueError('Invalid regularization experiment id')
    root = Path(config['root'])
    prerequisite_id = config['prerequisite_experiment']
    if Path(prerequisite_id).name != prerequisite_id or not prerequisite_id.startswith('dev_lr0003_seed42_'):
        raise ValueError('Invalid prerequisite experiment id')
    base = root/'dev'/'experiments'/prerequisite_id
    prerequisite = base/'report.json'
    folder = root/'dev'/'experiments'/experiment_id; folder.mkdir(parents=True,exist_ok=True)
    scheduled = dict(config=config,source_manifest=sha256(config['chunks'][0]['manifest']),
                     reference_metadata=sha256(base/'experiment.json'),
                     packed={s:sha256(root/'dev'/'packed'/s/'manifest.json') for s in ('train','val')},
                     code={n:sha256(Path(__file__).parent/n) for n in
                           ('dev_regularization_trial.py','regularization_report.py','models.py','dataset.py',
                            'packed_dataset.py','audio_utils.py','train_utils.py','visualizer.py','training_artifacts.py','workflow_lock.py')})
    scheduled_path=folder/'queued.json'
    if scheduled_path.exists() and read_json_snapshot(scheduled_path)!=scheduled:
        raise ValueError('Queued experiment code/settings/data changed')
    atomic_json_save(scheduled,scheduled_path)
    wait_reference(config, parent, prerequisite)
    if sha256(config['chunks'][0]['manifest'])!=scheduled['source_manifest'] or sha256(base/'experiment.json')!=scheduled['reference_metadata']:
        raise ValueError('Reference/data changed while waiting')
    if any(sha256(Path(__file__).parent/n)!=value for n,value in scheduled['code'].items()):
        raise ValueError('Queued code changed while waiting')
    if any(sha256(root/'dev'/'packed'/s/'manifest.json')!=value for s,value in scheduled['packed'].items()):
        raise ValueError('Packed manifests changed while waiting')
    with waiting_workflow_lease(root, 'dev_regularization_trial', parent):
        require_space(root, reserve_gib=config.get('reserve_gib',100))
        reference = read_json_snapshot(base/'experiment.json')
        baseline = read_json_snapshot(base/'report.json')
        if not baseline.get('complete') or [r['model'] for r in baseline['reports']] != list(MODEL_ORDER):
            raise ValueError('Completed reference experiment required')
        if any(config.get(k) != v for k,v in reference['config'].items() if k != 'experiment_kind'):
            raise ValueError('Regularization trial changed reference settings other than weight decay')
        original_reference = read_json_snapshot(root/'dev'/'experiments'/'dev_fp32_seed42_20261012'/'experiment.json')
        for name in ('models.py','dataset.py','packed_dataset.py','audio_utils.py','train_utils.py','visualizer.py','training_artifacts.py'):
            if sha256(Path(__file__).parent/name) != original_reference['code'][name]:
                raise ValueError(f'Trained model/input code changed: {name}')
        parent.update(total=0, phase='Validate Dev reference and pilot')
        source = chunk_datasets(config['chunks'][0], config, include_test=False)
        validate_pilot(original_reference['config'], source)
        data = {}
        try:
            for split in ('train','val'):
                data[split] = PackedDataset(source[split], root/'dev'/'packed'/split/'manifest.json')
                if data[split].checkpoint_signature != reference['signatures'][split]:
                    raise ValueError('Dev source signatures changed')
            originals = {str(base/r['model']/f'{kind}_checkpoint.pt'): sha256(base/r['model']/f'{kind}_checkpoint.pt')
                         for r in baseline['reports'] for kind in ('best','last')}
            folder = root/'dev'/'experiments'/experiment_id; folder.mkdir(parents=True, exist_ok=True)
            identity = dict(config=config, reference_sha256=sha256(base/'experiment.json'), baseline_checkpoints=originals,
                            source_manifest=file_identity(config['chunks'][0]['manifest']),
                            signatures=reference['signatures'], sources={s:source_identities(d) for s,d in source.items()},
                            examples=file_identity(config['artifact_examples']),
                            code={n:sha256(Path(__file__).parent/n) for n in ('dev_regularization_trial.py','regularization_report.py','workflow_lock.py')})
            path = folder/'experiment.json'
            if path.exists() and read_json_snapshot(path) != identity:
                raise ValueError('Regularization experiment code/settings/data changed; do not reuse id')
            atomic_json_save(identity,path)
            samples = fixed_validation_samples(source['val'], config['artifact_examples'])
            cohort = dict(experiment_id=experiment_id, lr=.0003, weight_decay=.0001, signatures=reference['signatures'])
            reports = []
            forecasts = {r['model']: sum(r['runtime']['phases'].get(k,0) for k in ('training','validation','checkpoint','export')) for r in baseline['reports']}
            def progress(name, done, speed):
                remaining = (5*len(data['train'])-done)/speed if speed else forecasts[name]
                future = sum(forecasts[n] for n in MODEL_ORDER[MODEL_ORDER.index(name)+1:])
                parent.update(total=20*len(data['train']),completed=len(reports)*5*len(data['train'])+done,unit='frames',
                              model=name,phase='training',queue_eta_seconds=remaining+future,
                              eta_source='Measured current model + reference experiment')
            for name in MODEL_ORDER:
                if parent.stopping():
                    raise InterruptedError('LR queue stopped')
                directory=parent.directory/experiment_id/name
                with Monitor(directory,'dev_training_model',model=name,chunk='Dev WD=0.0001') as child, stage_logs(directory):
                    stop=child.stopping;child.stopping=lambda:parent.stopping() or stop()
                    original = next(r for r in baseline['reports'] if r['model']==name)
                    result=train_regularized_model(config,data,samples,folder/name,name,child,cohort,progress,
                                                   expected_initial=original['initial_state_sha256'])
                reports.append(result)
                atomic_json_save(dict(complete=False,experiment_id=experiment_id,reports=reports),folder/'report.json')
            comparisons={}
            for r in reports:
                for kind in ('best','last'):
                    if parent.stopping():
                        raise InterruptedError('Stopped before trial audit')
                    directory=parent.directory/experiment_id/(r['model']+'_'+kind+'_audit')
                    with Monitor(directory,'dev_diagnostic_task',model=r['model'],phase='per-string Val '+kind) as child, stage_logs(directory):
                        stop=child.stopping;child.stopping=lambda:parent.stopping() or stop()
                        model,state=checkpoint_model(folder/r['model']/f'{kind}_checkpoint.pt',r['model'],reference['signatures'],kind=='last')
                        comparisons[r['model']+'_'+kind]=evaluate_strings(model,data['val'],config['device'],child,state['history'][-1]['validation'])
                        atomic_json_save(comparisons,folder/'per_string.json')
                        # Audit actual checkpoint tensors on CPU, without training.
                        model.cpu()
                        optimizer=torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=.0001)
                        optimizer.load_state_dict(state['optimizer_state_dict'])
                        if any(group['weight_decay']!=.0001 for group in optimizer.param_groups):
                            raise ValueError('Checkpoint optimizer has unexpected weight decay')
            for path,digest in originals.items():
                if sha256(path) != digest:
                    raise ValueError('Reference checkpoint changed')
            for d in data.values():
                d.assert_unchanged()
            final=dict(complete=True,experiment_id=experiment_id,reports=reports,per_string=comparisons,test_used=False,
                       reference=prerequisite_id)
            atomic_json_save(dict(final,complete=False),folder/'report.json')
            from regularization_report import regularization_report
            parent.update(phase='CPU audit + comparison report',queue_eta_seconds=None)
            regularization_report(folder,final,baseline)
            atomic_json_save(final,folder/'report.json')
            parent.update(completed=20*len(data['train']),total=20*len(data['train']),unit='frames',queue_eta_seconds=0)
            project_event(f'Weight-decay trial {experiment_id} completed: four models, five epochs, CPU audit/report; no Test or GuitarSet evaluation.')
        finally:
            for dataset in data.values():
                dataset.close()
