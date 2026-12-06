"""Isolated one-pass pilots for the specified 1D U-Net++ and LinkNet."""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import time
import subprocess
import sys

import torch
import models
from audio_utils import atomic_json_save, atomic_torch_save, file_identity
from benchmark_workflow import digest
from dev_pilot import FrameSelection, select_frames, verify_examples
from dev_training import project_event, reconcile_steps
from experiment_runner import chunk_datasets, seed_all, stage_logs
from packed_dataset import PackedDataset
from process_monitor import Monitor, read_json_snapshot, require_space
from profile_workflow import memory_sample
from training_artifacts import EpochArtifacts, compare_histories, fixed_validation_samples
from train_utils import train_model
from workflow_lock import waiting_workflow_lease

MODEL_ORDER = ('FrequencyUNetPlusPlus', 'FrequencyLinkNet')
PARAMETERS = dict(FrequencyUNetPlusPlus=2054620, FrequencyLinkNet=2278204)
SETTINGS = dict(seed=42, learning_rate=.0003, weight_decay=0., epochs=1,
                precision='float32', context_frames=1, silence_weight=.1, num_workers=0)


def pin_identity(path, value):
    if path.exists() and read_json_snapshot(path) != value:
        raise ValueError('Architecture pilot code/config/data changed; use a new attempt ID')
    atomic_json_save(value, path)


def checked_selection(source, reference):
    indices = reference['indices']
    for split, count, seed in (('train', 32768, 42), ('val', 8192, 43)):
        if indices[split] != select_frames(source[split], count, seed):
            raise ValueError(f'Prior {split} pilot indices changed')
        selected = FrameSelection(source[split], indices[split])
        if selected.checkpoint_signature != reference['signatures'][split]:
            raise ValueError(f'Prior {split} pilot signature changed')
    return indices


def acceptance_tests(folder, monitor):
    """Full suite must pass at this exact source revision before CUDA pilots."""
    project = Path(__file__).parent
    files = list(project.glob('*.py')) + list((project/'tests').glob('test*.py'))
    identity = {str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    receipt = folder/'tests_passed.json'
    if receipt.exists() and read_json_snapshot(receipt) == identity:
        monitor.event('full_tests_reused', source_identity=identity)
        return
    directory = monitor.directory/folder.name/'tests'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'launcher.stdout.log').open('a', encoding='utf-8') as out, (directory/'launcher.stderr.log').open('a', encoding='utf-8') as err:
        process = subprocess.Popen([sys.executable, '-u', str(project/'run_monitored_tests.py'), '--monitor', str(directory)],
                                   cwd=project, stdout=out, stderr=err)
        while process.poll() is None:
            if monitor.stopping():
                (directory/'stop.request').touch()
            monitor.update(phase='Full acceptance suite; pilot not started', total=0)
            time.sleep(1)
        if monitor.stopping():
            raise InterruptedError('Architecture queue stopped during acceptance tests')
        if process.returncode != 0 or read_json_snapshot(directory/'status.json')['state'] != 'completed':
            raise RuntimeError(f'Full test suite failed; inspect {directory}')
    current = {str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    if current != identity:
        raise ValueError('Code changed during acceptance suite')
    atomic_json_save(identity, receipt)


def run_model(name, config, data, examples, folder, monitor, batch_size, cohort, parent_update=lambda done: None):
    """Check the first-step stop, resume, and completed-budget no-op restore."""
    began = time.perf_counter()
    seed_all(42)
    device = config['device']
    if device == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = getattr(models, name)().to(device)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS[name]:
        raise ValueError('Architecture differs from the specified parameter count')
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003, weight_decay=0.)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'last_checkpoint.pt'
    if not path.exists() and any((folder/n).exists() for n in ('runtime.json', 'result.json', 'resume_verified.json')):
        raise ValueError('Pilot checkpoint missing; refusing to restart an existing model silently')
    saved = torch.load(path, weights_only=True, map_location='cpu') if path.exists() else None
    step_path = folder/'step_loss.jsonl'
    reconcile_steps(step_path, saved or dict(global_step=0))
    runtime_path = folder/'runtime.json'
    runtime = read_json_snapshot(runtime_path) if runtime_path.exists() else dict(
        phases={}, peak_ram_bytes=0, peak_gpu_bytes=0, initialization_seconds=0.)
    runtime['initialization_seconds'] += time.perf_counter()-began
    phases, active = runtime['phases'], {}
    batches = math.ceil(len(data['train'])/batch_size)
    monitor.update(total=len(data['train']), completed=min((saved or {}).get('global_step', 0)*batch_size, len(data['train'])),
                   unit='frames', batch_size=batch_size, total_batches=batches)
    artifacts = EpochArtifacts(folder/'artifacts', model, f'{name} | short Dev pilot LR=0.0003',
                               samples=examples, history=saved['history'] if saved else (), cohort=cohort)

    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()

    def snapshot():
        atomic_json_save(runtime, runtime_path)

    def phase(key, event):
        sync()
        now = time.perf_counter()
        if event == 'start':
            active[key] = now
            monitor.update(phase=key)
        else:
            duration = now-active.pop(key)
            phases[key] = phases.get(key, 0.)+duration
            if key == 'checkpoint' and 'training' in active:
                active['training'] += duration

    def checkpoint(destination, step):
        monitor.update(last_checkpoint_at=time.time(), checkpoint=destination)
        monitor.event('checkpoint', step=step, path=destination)
        snapshot()

    def batch(epoch, index, step, loss):
        require_space(config['root'], reserve_gib=config.get('reserve_gib', 100))
        with step_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(epoch=1, batch=index+1, step=step, loss=loss))+'\n')
        sample = memory_sample()
        runtime['peak_ram_bytes'] = max(runtime['peak_ram_bytes'], sample['ram_bytes'])
        runtime['peak_gpu_bytes'] = max(runtime['peak_gpu_bytes'], sample['gpu_peak_bytes'])
        elapsed = phases.get('training', 0.)+time.perf_counter()-active['training']
        done = min((index+1)*batch_size, len(data['train']))
        speed = done/elapsed if elapsed > 0 else None
        monitor.update(completed=done, epoch=1, batch=index+1, loss=loss, phase='training',
                       measured_speed=speed, queue_eta_seconds=(len(data['train'])-done)/speed if speed else None,
                       ram_bytes=sample['ram_bytes'], gpu_memory_bytes=sample['gpu_peak_bytes'],
                       free_gpu_bytes=sample['gpu_free_bytes'], last_success=f'optimizer step {step}')
        parent_update(done)

    def validation(done, total):
        if monitor.stopping():
            raise InterruptedError('Architecture pilot stopped during validation')
        monitor.update(phase='validation', validation_completed=done, validation_total=total)

    def export(item):
        start = time.perf_counter()
        artifacts(item)
        save_maps(1)
        phases['export'] = phases.get('export', 0.)+time.perf_counter()-start
        monitor.update(validation=item['validation'])
        snapshot()

    def save_maps(epoch):
        from visualizer import extract_feature_maps
        for i, (frame, metadata) in enumerate(examples):
            maps = extract_feature_maps(model, frame.unsqueeze(0).to(device))
            atomic_torch_save(dict(maps=maps, metadata=metadata, epoch=epoch),
                              folder/'artifacts'/f'maps_epoch_{epoch:03d}_sample_{i:02d}.pt')

    if saved is None:
        started = time.perf_counter()
        artifacts.activations(0)
        save_maps(0)
        phases['export'] = phases.get('export', 0.)+time.perf_counter()-started
    options = dict(num_epochs=1, checkpoint_dir=folder, batch_size=batch_size, device=device, seed=42,
                   silence_weight=.1, checkpoint_every_steps=1, checkpoint_every_seconds=300,
                   on_phase=phase, on_batch=batch, on_checkpoint=checkpoint, on_epoch=export, on_validation=validation)
    marker = folder/'resume_verified.json'
    try:
        if monitor.stopping():
            raise InterruptedError('Architecture pilot stopped before training')
        if not marker.exists():
            if saved and saved['global_step'] > 1:
                raise ValueError('Missing first-step resume receipt')
            if not saved or saved['global_step'] == 0:
                train_model(model, optimizer, data['train'], data['val'], should_stop=lambda: True, **options)
            state = torch.load(path, weights_only=True, map_location='cpu')
            if state['global_step'] != 1 or state['next_batch'] != 1:
                raise ValueError('First-step saved cursor mismatch')
            atomic_json_save(dict(first_saved_step=1), marker)
            monitor.event('first_step_stop_verified', step=1)
        history = train_model(model, optimizer, data['train'], data['val'], should_stop=monitor.stopping, **options)
        if len(history) != 1 or monitor.stopping():
            raise InterruptedError('Architecture pilot stopped; checkpoint retained')
        # A crash after the epoch checkpoint may precede its export callback.
        export(history[0])
        state = torch.load(path, weights_only=True, map_location='cpu')
        before = digest([model.state_dict(), optimizer.state_dict(), history, state['rng_state']])
        restored = train_model(model, optimizer, data['train'], data['val'], should_stop=monitor.stopping, **options)
        after = torch.load(path, weights_only=True, map_location='cpu')
        if (restored != history or before != digest([model.state_dict(), optimizer.state_dict(), restored, after['rng_state']]) or
                after['epoch'] != 1 or after['next_batch'] != 0 or after['global_step'] != batches):
            raise ValueError('Completed-budget restore changed pilot state')
        from training_artifacts import plt
        rows = [json.loads(line) for line in step_path.read_text(encoding='utf-8').splitlines()]
        fig, ax = plt.subplots(figsize=(9, 3), layout='constrained')
        ax.plot([r['step'] for r in rows], [r['loss'] for r in rows])
        ax.set(title=f'{name} | short Dev pilot', xlabel='Optimizer step', ylabel='Train batch loss')
        fig.savefig(folder/'artifacts'/'step_loss.png', dpi=150)
        plt.close(fig)
        training = phases.get('training', 0.)
        result = dict(model=name, complete=True, parameters=PARAMETERS[name], batch_size=batch_size,
                      settings=SETTINGS, history=history, validation=history[0]['validation'], global_step=after['global_step'],
                      resume_verified=True, completed_restore_verified=True, runtime=runtime,
                      frames_per_second=len(data['train'])/training,
                      invocation_seconds=time.perf_counter()-began, checkpoint=str(path))
        atomic_json_save(result, folder/'result.json')
        monitor.update(completed=len(data['train']), phase='completed', queue_eta_seconds=0)
        return result
    finally:
        snapshot()


def dev_architecture_pilot(config, monitor, attempt_id):
    if not attempt_id or Path(attempt_id).name != attempt_id or attempt_id in ('.', '..'):
        raise ValueError('A path-safe attempt ID is required')
    if len(config['chunks']) != 1 or config['chunks'][0]['id'] != 'synthtab_dev':
        raise ValueError('Isolated Dev configuration required')
    if config.get('learning_rate') != .0003 or config.get('seed') != 42:
        raise ValueError('Pilot requires seed42 and LR=0.0003')
    root = Path(config['root'])
    folder = root/'dev'/'architecture_pilots'/attempt_id
    folder.mkdir(parents=True, exist_ok=True)
    with waiting_workflow_lease(root, 'dev_architecture_pilot', monitor):
        require_space(root, reserve_gib=config.get('reserve_gib', 100))
        acceptance_tests(folder, monitor)
        seed_all(42)
        monitor.update(total=0, phase='Checking Dev sources and saved selection')
        started = time.perf_counter()
        source = chunk_datasets(config['chunks'][0], config)
        data = {}
        try:
            prior = read_json_snapshot(root/'dev'/'pilot_result.json')
            if not prior.get('complete'):
                raise ValueError('Completed prior Dev pilot required')
            reference_path = Path(prior['selection'])
            reference = read_json_snapshot(reference_path)
            if reference['manifest'] != file_identity(config['chunks'][0]['manifest']):
                raise ValueError('Dev manifest changed since prior pilot')
            indices = checked_selection(source, reference)
            for s in ('train', 'val'):
                data[s] = PackedDataset(source[s], root/'dev'/'packed'/s/'manifest.json')
            packed = data
            selected = {s: FrameSelection(packed[s], indices[s]) for s in ('train', 'val')}
            if selected['train'].group_ids & selected['val'].group_ids:
                raise ValueError('Dev group leakage')
            names = ('models.py', 'dev_architecture_pilot.py', 'architecture_pilot_report.py', 'dev_pilot.py',
                     'dataset.py', 'packed_dataset.py', 'audio_utils.py', 'train_utils.py', 'visualizer.py',
                     'training_artifacts.py', 'experiment_runner.py', 'workflow_lock.py')
            identity = dict(config=config, settings=SETTINGS, selection_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                            manifest_sha256=hashlib.sha256(Path(config['chunks'][0]['manifest']).read_bytes()).hexdigest(),
                            examples_sha256=hashlib.sha256(Path(config['artifact_examples']).read_bytes()).hexdigest(),
                            signatures={s:d.checkpoint_signature for s,d in selected.items()},
                            packed={s:file_identity(d.path) for s,d in packed.items()},
                            code={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in names})
            pin_identity(folder/'identity.json', identity)
            atomic_json_save(reference, folder/'selection.json')
            child_dir = monitor.directory/attempt_id/'equivalence'
            child_dir.mkdir(parents=True, exist_ok=True)
            with stage_logs(child_dir), Monitor(child_dir, 'dev_equivalence', chunk='Dev Train/Val') as child:
                child.stopping = lambda: monitor.stopping() or (child_dir/'stop.request').exists()
                for split in ('train', 'val'):
                    verify_examples(source[split], packed[split], indices[split], child)
            examples = fixed_validation_samples(source['val'], config['artifact_examples'])
            init_seconds = time.perf_counter()-started
            batch = 256
            batch_receipt = folder/'batch.json'
            if batch_receipt.exists():
                batch = read_json_snapshot(batch_receipt)['batch_size']
                if type(batch) is not int or batch < 1 or batch > 256 or batch & (batch-1):
                    raise ValueError('Invalid saved batch size')
            while True:
                atomic_json_save(dict(batch_size=batch), batch_receipt)
                reports = []
                try:
                    cohort = dict(signatures=identity['signatures'], batch_size=batch, settings=SETTINGS)
                    for name in MODEL_ORDER:
                        if monitor.stopping():
                            raise InterruptedError('Architecture pilot queue stopped')
                        monitor.update(total=2*32768, completed=len(reports)*32768, unit='frames', model=name,
                                       phase='Pilot model; total ETA awaits measurements')
                        child_dir = monitor.directory/attempt_id/f'batch_{batch}'/name
                        child_dir.mkdir(parents=True, exist_ok=True)
                        with stage_logs(child_dir), Monitor(child_dir, 'dev_architecture_model', model=name, chunk='Dev pilot') as child:
                            child.stopping = lambda: monitor.stopping() or (child_dir/'stop.request').exists()
                            result = run_model(name, config, selected, examples, folder/f'batch_{batch}'/name, child, batch, cohort,
                                               parent_update=lambda done: monitor.update(completed=len(reports)*32768+done))
                        result['estimated_train_5_epochs_seconds'] = 5*len(source['train'])/result['frames_per_second']
                        result['estimated_val_5_epochs_seconds'] = 5*len(source['val'])*result['runtime']['phases'].get('validation',0)/len(selected['val'])
                        reports.append(result)
                        atomic_json_save(dict(complete=False, batch_size=batch, reports=reports), folder/'report.json')
                        monitor.update(completed=len(reports)*32768, last_success=name)
                    break
                except torch.cuda.OutOfMemoryError:
                    monitor.event('oom_retry_both_from_scratch', failed_batch=batch)
                    if batch == 1:
                        raise
                    batch //= 2
                    gc.collect()
                    torch.cuda.empty_cache()
                    monitor.update(completed=0, phase=f'OOM: retry both models at batch {batch}')
            for dataset in packed.values():
                dataset.assert_unchanged()
            if monitor.stopping():
                raise InterruptedError('Architecture queue stopped before report export')
            if any(hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() != value
                   for n, value in identity['code'].items()):
                raise ValueError('Code changed during architecture pilot')
            result = dict(complete=False, attempt=attempt_id, batch_size=batch, reports=reports,
                          settings=SETTINGS, train_frames=32768, val_frames=8192,
                          full_train_frames=len(source['train']), full_val_frames=len(source['val']),
                          group_coverage={s:len(d.group_ids) for s,d in selected.items()}, initialization_seconds=init_seconds,
                          reference_pilot=prior['attempt'], test_used=False, guitarset_used=False, main_training_started=False)
            compare_histories(folder/f'batch_{batch}', cohort, pattern='*/artifacts/curves.json')
            atomic_json_save(result, folder/'report.json')
            from architecture_pilot_report import export_report
            export_report(folder, result, prior)
            result['complete'] = True
            atomic_json_save(result, folder/'report.json')
            project_event(f'Architecture pilots {attempt_id}: U-Net++ and LinkNet completed one Dev pass at batch {batch}; no main training or Test. PDF awaits visual review.')
            monitor.update(completed=65536, total=65536, queue_eta_seconds=0, last_success=str(folder/'REPORT.pdf'))
        finally:
            for dataset in data.values():
                dataset.close()
