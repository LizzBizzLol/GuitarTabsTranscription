"""Bounded diagnostics under one exclusive parent lease; never main training."""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch.utils.data import DataLoader

from audio_utils import atomic_json_save, external_path
from experiment_runner import MODEL_ORDER, PilotDataset, chunk_datasets, pilot, seed_all, stage_logs
import models
from process_monitor import Monitor, alive, read_json_snapshot, require_space
from train_utils import GuitarTabLoss, ResumableBatchSampler


VARIANTS = {'baseline': {}, 'lru64': {'lru_size': 64, 'lru_bytes': 2 * 2**30},
            'validated': {'lru_size': 64, 'lru_bytes': 2 * 2**30, 'reuse_validation': True}}


def memory_sample():
    if os.name == 'nt':
        class Counters(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in ('peak_working_set', 'working_set', 'peak_paged',
                'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        api.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        if not api(ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        ram = counters.working_set
    else:
        import resource
        ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
    return dict(ram_bytes=ram, gpu_free_bytes=free, gpu_total_bytes=total,
                gpu_peak_bytes=torch.cuda.max_memory_allocated() if total else 0)


def tensor_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def step(model, optimizer, criterion, batch, device):
    features, targets = (t.to(device) for t in batch)
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(features), targets)
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all()
                                      for p in model.parameters()):
        raise ValueError('Non-finite diagnostic loss/gradient')
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Non-finite diagnostic weights')
    return float(loss.detach())


def synchronize(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def loader_for(data):
    return DataLoader(data, batch_sampler=ResumableBatchSampler(len(data), 256, 42, 0),
                      num_workers=0, generator=torch.Generator().manual_seed(42))


def worker(job, monitor):
    config = job['config']
    device = config['device']
    seed_all(42)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    datasets = chunk_datasets(config['chunks'][0], config)
    init_seconds = time.perf_counter() - started
    init_stats = dict(datasets['train'].stats)
    data = PilotDataset(datasets['train'], 16, 32768)
    base = datasets['train']
    if len(data) < 68 * 256:
        raise ValueError('Pilot subset cannot supply 4 warmup + 64 full batches')
    boundary_start = time.perf_counter()
    data.assert_unchanged()
    boundary_seconds = time.perf_counter() - boundary_start
    result = dict(model=job['model'], variant=job['variant'], init_seconds=init_seconds,
                  boundary_seconds=boundary_seconds, signature=data.checkpoint_signature,
                  frames=len(data), batch_size=256, seed=42, init_stats=init_stats)
    if job['phases']:
        base.stats = dict.fromkeys(base.stats, 0)
        cpu_batches, timings = [], []
        iterator = iter(loader_for(data))
        for index in range(16):
            if monitor.stopping():
                raise InterruptedError('Profile stopped')
            began = time.perf_counter()
            cpu_batches.append(next(iterator))
            timings.append(time.perf_counter() - began)
            monitor.update(phase='data_only', total=16, completed=index + 1, unit='steps')
        result['data_only'] = dict(seconds=sum(timings), batches=16, stats=dict(base.stats))
        seed_all(42)
        model = getattr(models, job['model'])().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        criterion = GuitarTabLoss().to(device)
        resident = [tuple(t.to(device) for t in batch) for batch in cpu_batches]
        for batch in resident[:4]:
            step(model, optimizer, criterion, batch, device)
        synchronize(device)
        began = time.perf_counter()
        for index, batch in enumerate(resident):
            if monitor.stopping():
                raise InterruptedError('Profile stopped')
            loss = step(model, optimizer, criterion, batch, device)
            monitor.update(phase='gpu_only', total=16, completed=index + 1, loss=loss, unit='steps')
        synchronize(device)
        result['gpu_only'] = dict(seconds=time.perf_counter() - began, batches=16)
        del model, optimizer, criterion, resident, cpu_batches
        if device == 'cuda':
            torch.cuda.empty_cache()
    seed_all(42)
    model = getattr(models, job['model'])().to(device)
    initial_hash = tensor_digest(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    criterion = GuitarTabLoss().to(device)
    iterator = iter(loader_for(data))
    for _ in range(4):
        if monitor.stopping():
            raise InterruptedError('Profile stopped during warmup')
        step(model, optimizer, criterion, next(iterator), device)
    synchronize(device)
    base.stats = dict.fromkeys(base.stats, 0)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    data_seconds = compute_seconds = 0
    losses = []
    samples = []
    began = time.perf_counter()
    for index in range(64):
        if monitor.stopping():
            raise InterruptedError('Profile stopped')
        tick = time.perf_counter()
        batch = next(iterator)
        data_seconds += time.perf_counter() - tick
        synchronize(device)
        tick = time.perf_counter()
        losses.append(step(model, optimizer, criterion, batch, device))
        synchronize(device)
        compute_seconds += time.perf_counter() - tick
        sample = memory_sample()
        samples.append(sample)
        monitor.update(phase='full_profile', total=64, completed=index + 1, unit='steps',
                       loss=losses[-1], model=job['model'], **sample,
                       gpu_memory_bytes=sample['gpu_peak_bytes'], last_success=f'profile step {index + 1}')
    elapsed = time.perf_counter() - began
    result['full'] = dict(seconds=elapsed, data_seconds=data_seconds, compute_seconds=compute_seconds,
                          steps=64, frames_per_second=64 * 256 / elapsed, stats=dict(base.stats),
                          initial_hash=initial_hash, final_hash=tensor_digest(model.state_dict()), losses=losses,
                          peak_ram_bytes=max(s['ram_bytes'] for s in samples),
                          peak_gpu_bytes=max(s['gpu_peak_bytes'] for s in samples),
                          min_gpu_free_bytes=min(s['gpu_free_bytes'] for s in samples))
    atomic_json_save(result, job['result_path'])
    return result


def validate_worker_job(job_path):
    job = read_json_snapshot(job_path)
    root = external_path(job['config']['root'])
    path = Path(job_path).resolve()
    if root / 'diagnostics' not in path.parents:
        raise ValueError('Diagnostic job must be below the external diagnostics root')
    lease = read_json_snapshot(root / 'workflow_locks' / 'exclusive.lock')
    if lease['command'] != 'profile' or lease['pid'] != job['parent_pid'] or not alive(lease['pid']):
        raise ValueError('A live exclusive profile parent is required')
    if job['model'] not in MODEL_ORDER or job['variant'] not in VARIANTS:
        raise ValueError('Invalid diagnostic model/variant')
    if job['config'].get('dataset_runtime', {}) != VARIANTS[job['variant']]:
        raise ValueError('Job runtime differs from the selected diagnostic variant')
    if Path(job['result_path']).resolve() != path.parent / 'result.json':
        raise ValueError('Invalid diagnostic result path')
    if root / 'monitors' / 'profile' not in Path(job['monitor_directory']).resolve().parents:
        raise ValueError('Invalid diagnostic monitor path')
    # Exclusive creation rejects accidental duplicate starts for the same job.
    with path.with_suffix('.claimed').open('x') as stream:
        stream.write(str(os.getpid()))
    return job


def execute_jobs(config, monitor, directory, jobs, *, concurrent=False):
    launched = []
    start = time.perf_counter()
    failure = None
    try:
        for ordinal, (name, variant, phases) in enumerate(jobs):
            child_dir = directory / f'{ordinal}_{name}_{variant}'
            child_dir.mkdir(parents=True, exist_ok=True)
            selected = copy.deepcopy(config)
            selected['dataset_runtime'] = VARIANTS[variant]
            relative = child_dir.relative_to(Path(config['root']) / 'diagnostics')
            monitor_dir = Path(config['root']) / 'monitors' / 'profile' / 'all' / relative
            job = dict(config=selected, model=name, variant=variant, phases=phases, parent_pid=os.getpid(),
                       result_path=str(child_dir / 'result.json'), monitor_directory=str(monitor_dir),
                       stop_file=str(child_dir / 'stop.request'), parent_stop=str(monitor.directory / 'stop.request'))
            path = child_dir / 'job.json'
            atomic_json_save(job, path)
            out = (child_dir / 'launch.stdout.log').open('a', encoding='utf-8')
            err = (child_dir / 'launch.stderr.log').open('a', encoding='utf-8')
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--job', str(path)],
                                     stdout=out, stderr=err)
            out.close(); err.close()
            launched.append((child, child_dir))
            if not concurrent:
                while child.poll() is None:
                    if monitor.stopping():
                        (child_dir / 'stop.request').touch()
                    time.sleep(.5)
                if child.returncode or monitor.stopping():
                    raise InterruptedError('Diagnostic stopped') if monitor.stopping() else RuntimeError(f'Diagnostic failed: {child_dir}')
        while any(child.poll() is None for child, _ in launched):
            failed = next((str(folder) for child, folder in launched if child.poll() not in (None, 0)), None)
            if failed or monitor.stopping():
                failure = failed or 'stop requested'
                for child, folder in launched:
                    if child.poll() is None:
                        (folder / 'stop.request').touch()
            time.sleep(.5)
        if failure or any(child.returncode for child, _ in launched):
            raise InterruptedError('Diagnostic stopped') if monitor.stopping() else RuntimeError(f'Diagnostic pair failed: {failure}')
        return [read_json_snapshot(folder / 'result.json') for _, folder in launched], time.perf_counter() - start
    finally:
        # Do not release the parent lease while an owned child is still running.
        for child, folder in launched:
            if child.poll() is None:
                (folder / 'stop.request').touch()
        for child, _ in launched:
            child.wait()


def optimization_accepted(baseline, candidate):
    a, b = baseline['full'], candidate['full']
    return (b['seconds'] <= .9 * a['seconds'] and b['peak_ram_bytes'] <= 6 * 2**30
            and a['initial_hash'] == b['initial_hash'] and a['final_hash'] == b['final_hash']
            and baseline['signature'] == candidate['signature'])


def profile_workflow(config, monitor):
    if config['device'] != 'cuda' or not torch.cuda.is_available():
        raise ValueError('The real parallel benchmark requires CUDA')
    root = external_path(config['root'])
    require_space(root, 2 * 2**30, config.get('reserve_gib', 100))
    attempt = str(time.time_ns())
    directory = root / 'diagnostics' / attempt
    result = dict(attempt=attempt, complete=False, baseline=None, candidates=[], selected='baseline')
    def save():
        atomic_json_save(result, directory / 'report.json')
    def phase(label):
        monitor.update(current_file=label, phase=label)
        monitor.event('profile_phase', phase=label)
    phase('baseline')
    values, _ = execute_jobs(config, monitor, directory / 'baseline', [('TabCNNBaseline', 'baseline', True)])
    result['baseline'] = values[0]
    save()
    full = values[0]['full']
    data_dominant = full['data_seconds'] >= full['compute_seconds']
    if data_dominant:
        phase('lru64')
        candidates, _ = execute_jobs(config, monitor, directory / 'lru64', [('TabCNNBaseline', 'lru64', True)])
        result['candidates'].extend(candidates)
        if optimization_accepted(values[0], candidates[0]):
            result['selected'] = 'lru64'
        save()
        if candidates[0]['full']['data_seconds'] >= candidates[0]['full']['compute_seconds']:
            phase('validated')
            candidates, _ = execute_jobs(config, monitor, directory / 'validated', [('TabCNNBaseline', 'validated', True)])
            result['candidates'].extend(candidates)
            accepted = [v for v in result['candidates'] if optimization_accepted(values[0], v)]
            if accepted:
                result['selected'] = min(accepted, key=lambda v: v['full']['seconds'])['variant']
            save()
    selected = result['selected']
    phase('sequential')
    sequential, elapsed = execute_jobs(config, monitor, directory / 'sequential', [(n, selected, False) for n in MODEL_ORDER])
    result['sequential'] = dict(reports=sequential, wall_seconds=elapsed)
    save()
    parallel = []
    elapsed = 0
    try:
        for index in (0, 2):
            phase(f'parallel_pair_{index // 2 + 1}')
            reports, wall = execute_jobs(config, monitor, directory / f'pair_{index // 2 + 1}',
                                         [(n, selected, False) for n in MODEL_ORDER[index:index + 2]], concurrent=True)
            parallel.extend(reports)
            elapsed += wall
            result['parallel_partial'] = parallel
            save()
        equivalent = all(a['full']['initial_hash'] == b['full']['initial_hash']
                         and a['full']['final_hash'] == b['full']['final_hash']
                         and a['signature'] == b['signature'] for a, b in zip(sequential, parallel))
        safe = min(v['full']['min_gpu_free_bytes'] for v in parallel) >= 512 * 2**20
        result['parallel'] = dict(reports=parallel, wall_seconds=elapsed, equivalent=equivalent,
                                  recommended=equivalent and safe and elapsed <= .85 * result['sequential']['wall_seconds'])
    except RuntimeError as exc:
        result['parallel'] = dict(recommended=False, error=str(exc))
        monitor.event('parallel_rejected', error=str(exc))
    save()
    if selected != 'baseline':
        phase('optimized_pilot')
        selected_config = copy.deepcopy(config)
        selected_config['dataset_runtime'] = VARIANTS[selected]
        config_path = directory / 'selected_config.json'
        atomic_json_save(selected_config, config_path)
        result['selected_config'] = str(config_path)
        # Still under this parent's exclusive lease. No ordinary runner bypass.
        child_dir = monitor.directory / attempt / 'optimized_pilot'
        with Monitor(child_dir, 'pilot') as child, stage_logs(child_dir):
            original_stop = child.stopping
            child.stopping = lambda: original_stop() or monitor.stopping()
            pilot(selected_config, child)
        result['optimized_pilot'] = read_json_snapshot(root / 'pilot_result.json')
    result['complete'] = True
    save()
    atomic_json_save(result, root / 'profile_result.json')
    monitor.update(completed=1, total=1, unit='stages', last_success=str(directory / 'report.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    job = validate_worker_job(args.job)
    directory = Path(job['monitor_directory'])
    directory.mkdir(parents=True, exist_ok=True)
    with stage_logs(directory):
        with Monitor(directory, 'profile_worker', model=job['model'], variant=job['variant']) as monitor:
            original_stop = monitor.stopping
            monitor.stopping = lambda: original_stop() or Path(job['stop_file']).exists() or Path(job['parent_stop']).exists()
            worker(job, monitor)
