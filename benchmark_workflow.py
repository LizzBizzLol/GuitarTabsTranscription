"""Sequential full-working-set diagnostics. Never adopts production settings."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch.utils.data import DataLoader, Dataset

from audio_utils import atomic_json_save, file_identity, external_path
from experiment_runner import MODEL_ORDER, chunk_datasets, seed_all, stage_logs
import models
from packed_dataset import BatchedDataset, PackedDataset, prepare_packed, source_identities
from process_monitor import Monitor, alive, read_json_snapshot, require_space
from profile_workflow import VARIANTS, memory_sample, synchronize, tensor_digest
from train_utils import GuitarTabLoss, ResumableBatchSampler, evaluate_model
from workflow_lock import registry_guard

LOADERS = ('baseline', 'lru64', 'validated', 'batched', 'packed')


def digest(value):
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v, torch.Tensor):
            h.update(str((v.dtype, tuple(v.shape))).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v, dict):
            for key in sorted(v, key=str):
                h.update(str(key).encode()); visit(v[key])
        elif isinstance(v, (list, tuple)):
            for item in v:
                visit(item)
        else:
            h.update(json.dumps(v, sort_keys=True).encode())
    visit(value)
    return h.hexdigest()


def code_signature():
    paths = ('benchmark_workflow.py', 'packed_dataset.py', 'dataset.py', 'audio_utils.py',
             'models.py', 'train_utils.py', 'experiment_runner.py', 'profile_workflow.py', 'process_monitor.py', 'workflow_lock.py')
    return digest({name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in paths})


def select_indices(length, count):
    if length < count:
        raise ValueError(f'Not enough frames: {length} < {count}')
    sampler = ResumableBatchSampler(length, 256, 42, 0)
    return list(itertools.islice(itertools.chain.from_iterable(sampler), count))


class IndexedDataset(Dataset):
    def __init__(self, source, indices):
        self.source, self.indices = source, indices
        self.checkpoint_signature = digest([source.checkpoint_signature, indices])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.source[self.indices[index]]

    def __getitems__(self, indices):
        mapped = [self.indices[i] for i in indices]
        batch = getattr(self.source, '__getitems__', None)
        return batch(mapped) if batch else [self.source[i] for i in mapped]

    def assert_unchanged(self):
        self.source.assert_unchanged()


def loader(data, size):
    return DataLoader(data, batch_size=size, shuffle=False, num_workers=0,
                      generator=torch.Generator().manual_seed(42))


def runtime(variant):
    return VARIANTS[variant] if variant in VARIANTS else VARIANTS['validated']


def wrapped(source, variant, packed_root, split):
    if variant == 'packed':
        return PackedDataset(source, Path(packed_root) / split / 'manifest.json')
    return BatchedDataset(source) if variant == 'batched' else source


def train_step(model, optimizer, criterion, batch, device, scaler):
    x, y = (t.to(device) for t in batch)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=scaler.is_enabled()):
        loss = criterion(model(x), y)
    if not torch.isfinite(loss):
        raise ValueError('Non-finite benchmark loss')
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    if not finite and not scaler.is_enabled():
        raise ValueError('Non-finite FP32 gradient')
    scaler.step(optimizer)
    scaler.update()
    if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise ValueError('Non-finite benchmark weights')
    return float(loss.detach()), int(not finite)


def worker(job, monitor):
    config = copy.deepcopy(job['config'])
    config['dataset_runtime'] = runtime(job['variant'])
    seed_all(42)
    start = time.perf_counter()
    sources = chunk_datasets(config['chunks'][0], config)
    if sources['train'].checkpoint_signature != job['source_signature'] or digest({s: source_identities(d) for s, d in sources.items()}) != job['identities_digest']:
        raise ValueError('Benchmark sources changed')
    if job['task'] == 'packing':
        for split in ('train', 'val'):
            monitor.update(current_file=split)
            prepare_packed(sources[split], Path(job['packed_root']) / split, monitor,
                           reserve_gib=config.get('reserve_gib', 100))
        return dict(state='completed', preparation_seconds=time.perf_counter() - start)
    views = {s: wrapped(d, job['variant'], job['packed_root'], s) for s, d in sources.items()}
    train = IndexedDataset(views['train'], job['train_indices'])
    val = IndexedDataset(views['val'], job['val_indices'])
    train.assert_unchanged(); val.assert_unchanged()
    result = dict(state='completed', model=job['model'], variant=job['variant'], batch_size=job['batch_size'],
                  amp=job['amp'], init_seconds=time.perf_counter() - start, signature=train.checkpoint_signature)
    phase_samples = [memory_sample()]
    size, device = job['batch_size'], config['device']
    def fresh():
        seed_all(42)
        model = getattr(models, job['model'])().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        scaler = torch.amp.GradScaler(device, enabled=job['amp'])
        return model, optimizer, scaler
    criterion = GuitarTabLoss().to(device)
    iterator = iter(loader(train, size))
    batches = []
    begin = time.perf_counter()
    for n in range(16):
        if monitor.stopping():
            raise InterruptedError('Benchmark stopped')
        batches.append(next(iterator))
        monitor.update(phase='data_only', total=16, completed=n + 1, unit='steps')
    result['cpu16_seconds'] = time.perf_counter() - begin
    phase_samples.append(memory_sample())
    model, optimizer, scaler = fresh()
    resident = [tuple(t.to(device) for t in b) for b in batches]
    gpu_skipped = 0
    for batch in resident[:4]:
        if monitor.stopping():
            raise InterruptedError('Benchmark stopped')
        _, skip = train_step(model, optimizer, criterion, batch, device, scaler)
        gpu_skipped += skip
    synchronize(device)
    begin = time.perf_counter()
    for n, batch in enumerate(resident):
        if monitor.stopping():
            raise InterruptedError('Benchmark stopped')
        _, skip = train_step(model, optimizer, criterion, batch, device, scaler)
        gpu_skipped += skip
        monitor.update(phase='gpu_only', total=16, completed=n + 1, unit='steps')
    synchronize(device)
    result['gpu16_seconds'] = time.perf_counter() - begin
    result['gpu_phase_skipped_amp_steps'] = gpu_skipped
    phase_samples.append(memory_sample())
    del model, optimizer, scaler, resident, batches, iterator
    if device == 'cuda':
        torch.cuda.empty_cache()
    # Reset loader validation/LRU so the full pass is not warmed by other phases.
    train.assert_unchanged()
    model, optimizer, scaler = fresh()
    result['initial_hash'] = tensor_digest(model.state_dict())
    iterator = iter(loader(train, size))
    skipped = 0
    examples = hashlib.sha256()
    for _ in range(4096 // size):
        if monitor.stopping():
            raise InterruptedError('Benchmark stopped')
        batch = next(iterator)
        examples.update(bytes.fromhex(digest(batch)))
        _, skip = train_step(model, optimizer, criterion, batch, device, scaler)
        skipped += skip
    synchronize(device)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    stats = views['train'].stats if isinstance(views['train'], PackedDataset) else sources['train'].stats
    for key in stats:
        stats[key] = 0
    samples, losses = [], []
    data_seconds = compute_seconds = 0.
    begin = time.perf_counter()
    for n in range(16384 // size):
        if monitor.stopping():
            raise InterruptedError('Benchmark stopped')
        tick = time.perf_counter(); batch = next(iterator)
        data_seconds += time.perf_counter() - tick
        examples.update(bytes.fromhex(digest(batch)))
        synchronize(device); tick = time.perf_counter()
        loss, skip = train_step(model, optimizer, criterion, batch, device, scaler)
        synchronize(device)
        compute_seconds += time.perf_counter() - tick
        skipped += skip; losses.append(loss)
        sample = memory_sample(); samples.append(sample)
        monitor.update(phase='full_profile', total=16384, completed=(n + 1) * size, unit='frames',
                       loss=loss, batch=n + 1, batch_size=size, amp=job['amp'], model=job['model'],
                       gpu_memory_bytes=sample['gpu_peak_bytes'], **sample)
    result.update(seconds=time.perf_counter() - begin, data_seconds=data_seconds, compute_seconds=compute_seconds,
                  examples_hash=examples.hexdigest(), final_hash=tensor_digest(model.state_dict()),
                  optimizer_hash=digest(optimizer.state_dict()), scaler_state=scaler.state_dict(),
                  skipped_amp_steps=skipped, finite=skipped == 0, losses=losses, stats=dict(stats),
                  peak_ram_bytes=max(s['ram_bytes'] for s in samples + phase_samples),
                  peak_gpu_bytes=max(s['gpu_peak_bytes'] for s in samples + phase_samples),
                  min_gpu_free_bytes=min(s['gpu_free_bytes'] for s in samples + phase_samples), phase_memory=phase_samples)
    result['frames_per_second'] = 16384 / result['seconds']
    monitor.update(phase='validation')
    result['validation'] = evaluate_model(model, val, criterion, batch_size=size, device=device,
                                          on_progress=lambda done, total: monitor.update(validation_completed=done, validation_total=total))
    atomic_json_save(dict(scaler=scaler.state_dict()), Path(job['result_path']).parent / 'scaler_state.json')
    for view in views.values():
        if isinstance(view, PackedDataset):
            view.close()
    return result


def guard_job(path):
    job = read_json_snapshot(path)
    root = external_path(job['config']['root'])
    folder = Path(path).resolve().parent
    if root / 'benchmarks' not in folder.parents:
        raise ValueError('Job outside benchmark root')
    lease = read_json_snapshot(root / 'workflow_locks' / 'exclusive.lock')
    if lease['command'] != 'benchmark' or lease['pid'] != job['parent_pid'] or not alive(lease['pid']):
        raise ValueError('Live exclusive benchmark parent required')
    if job['code_signature'] != code_signature() or job['variant'] not in LOADERS or job['batch_size'] not in (256, 512, 1024):
        raise ValueError('Invalid or changed benchmark job')
    if job['task'] not in ('measure', 'packing') or job['model'] not in MODEL_ORDER or type(job['amp']) is not bool:
        raise ValueError('Invalid benchmark task/model')
    if Path(job['result_path']).resolve() != folder / 'result.json' or root / 'monitors' / 'benchmark' not in Path(job['monitor_directory']).resolve().parents:
        raise ValueError('Invalid benchmark output paths')
    with registry_guard(folder):
        claim = folder / 'worker_claim.json'
        if claim.exists() and alive(read_json_snapshot(claim)['pid']):
            raise ValueError('Benchmark job already running')
        atomic_json_save(dict(pid=os.getpid()), claim)
    return job


def run_job(job, folder, monitor):
    folder.mkdir(parents=True, exist_ok=True)
    job = dict(job, parent_pid=os.getpid(), result_path=str(folder / 'result.json'),
               monitor_directory=str(monitor.directory / folder.name), parent_stop=str(monitor.directory / 'stop.request'))
    key = digest({k: v for k, v in job.items() if k not in ('parent_pid', 'parent_stop')})
    receipt = folder / 'receipt.json'
    if receipt.exists():
        saved = read_json_snapshot(receipt)
        if saved['key'] != key:
            raise ValueError('Completed benchmark job changed')
        value = read_json_snapshot(folder / 'result.json')
        if digest(value) != saved['result_digest']:
            raise ValueError('Benchmark result changed')
        monitor.event('job_reused', job=folder.name)
        return value
    atomic_json_save(job, folder / 'job.json')
    out = (folder / 'launch.stdout.log').open('a', encoding='utf-8')
    err = (folder / 'launch.stderr.log').open('a', encoding='utf-8')
    try:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--job', str(folder / 'job.json')], stdout=out, stderr=err)
    finally:
        out.close(); err.close()
    try:
        while child.poll() is None:
            if monitor.stopping():
                Path(job['monitor_directory']).mkdir(parents=True, exist_ok=True)
                (Path(job['monitor_directory']) / 'stop.request').touch()
            time.sleep(.5)
        if monitor.stopping():
            raise InterruptedError('Benchmark queue stopped')
        if child.returncode:
            raise RuntimeError(f'Benchmark child failed: {folder}')
    finally:
        if child.poll() is None:
            Path(job['monitor_directory']).mkdir(parents=True, exist_ok=True)
            (Path(job['monitor_directory']) / 'stop.request').touch()
        child.wait()
    value = read_json_snapshot(folder / 'result.json')
    if value['state'] == 'completed':
        atomic_json_save(dict(key=key, result_digest=digest(value)), receipt)
    return value


def choose_loader(results):
    current = results['validated']
    if not all(v['state'] == 'completed' for v in current):
        raise RuntimeError('Current loader cannot supply a valid reference measurement')
    candidates = []
    for variant, items in results.items():
        if not all(v['state'] == 'completed' for v in items):
            continue
        for a, b in zip(current, items):
            for key in ('signature', 'initial_hash', 'examples_hash', 'final_hash', 'optimizer_hash'):
                if a[key] != b[key]:
                    raise ValueError(f'Loader equivalence failed: {variant} {a["model"]} {key}')
        if all(v['peak_ram_bytes'] <= 6 * 2**30 for v in items) and sum(v['seconds'] for v in items) <= .9 * sum(v['seconds'] for v in current):
            candidates.append(variant)
    return min(candidates, key=lambda v: sum(x['seconds'] for x in results[v])) if candidates else 'validated'


def benchmark_workflow(config, monitor):
    monitor.update(total=41, completed=0, unit='stages', phase='benchmark')
    if config['device'] != 'cuda' or not torch.cuda.is_available():
        raise ValueError('Real benchmark requires CUDA')
    root = external_path(config['root'])
    require_space(root, reserve_gib=config.get('reserve_gib', 100))
    base_config = copy.deepcopy(config); base_config['dataset_runtime'] = VARIANTS['validated']
    sources = chunk_datasets(config['chunks'][0], base_config)
    identity = digest({s: source_identities(d) for s, d in sources.items()})
    common = dict(config=config, source_signature=sources['train'].checkpoint_signature, identities_digest=identity,
                  code_signature=code_signature(), train_indices=select_indices(len(sources['train']), 20480),
                  val_indices=select_indices(len(sources['val']), 8192))
    run_key = digest(common)
    folder = root / 'benchmarks' / run_key
    common['packed_root'] = str(folder / 'packed')
    result = dict(run_key=run_key, complete=False, loaders={}, numerical=[], selected_loader=None)
    completed = 0
    def save():
        atomic_json_save(result, folder / 'report.json')
    def execute(name, variant, size=256, amp=False, task='measure'):
        nonlocal completed
        if monitor.stopping():
            raise InterruptedError('Benchmark queue stopped')
        label = f'{task}_{variant}_{name}_{size}_{"amp" if amp else "fp32"}'
        monitor.update(current_file=label, phase='benchmark')
        monitor.event('job_started', job=label)
        value = run_job(dict(common, model=name, variant=variant, batch_size=size, amp=amp, task=task), folder / label, monitor)
        completed += 1
        monitor.update(completed=completed, last_success=label)
        monitor.event('job_finished', job=label, state=value['state'])
        return value
    for variant in LOADERS:
        if variant == 'packed':
            result['packing'] = execute(MODEL_ORDER[0], variant, task='packing')
            save()
        result['loaders'][variant] = []
        for name in MODEL_ORDER:
            result['loaders'][variant].append(execute(name, variant)); save()
    selected = choose_loader(result['loaders'])
    result['selected_loader'] = selected; save()
    for amp in (False, True):
        for size in (256, 512, 1024):
            for name in MODEL_ORDER:
                value = (result['loaders'][selected][MODEL_ORDER.index(name)] if size == 256 and not amp else execute(name, selected, size, amp))
                baseline = result['loaders'][selected][MODEL_ORDER.index(name)]
                value = dict(value, recommended=value['state'] == 'completed' and value.get('finite', False)
                             and value.get('min_gpu_free_bytes', 0) >= 512 * 2**20
                             and value.get('seconds', float('inf')) <= .9 * baseline['seconds'])
                result['numerical'].append(value); save()
    result['complete'] = True; save()
    result['recommendations'] = {name: min((v for v in result['numerical'] if v['model'] == name and v['recommended']),
                                         key=lambda v: v['seconds'], default=None) for name in MODEL_ORDER}
    save()
    atomic_json_save(result, root / 'benchmark_result.json')
    monitor.update(total=41, completed=completed, unit='stages', last_success=str(folder / 'report.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    job = guard_job(parser.parse_args().job)
    directory = Path(job['monitor_directory']); directory.mkdir(parents=True, exist_ok=True)
    with stage_logs(directory):
        try:
            with Monitor(directory, 'benchmark_worker', model=job['model'], variant=job['variant'], batch_size=job['batch_size'], amp=job['amp']) as monitor:
                own_stop = monitor.stopping
                monitor.stopping = lambda: own_stop() or Path(job['parent_stop']).exists()
                result = worker(job, monitor)
                atomic_json_save(result, job['result_path'])
        except RuntimeError as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and 'deterministic' not in str(exc).lower():
                raise
            result = dict(state='oom' if isinstance(exc, torch.cuda.OutOfMemoryError) else 'unsupported',
                          model=job['model'], variant=job['variant'], batch_size=job['batch_size'], amp=job['amp'], error=str(exc))
            atomic_json_save(result, job['result_path'])
            print(f"Benchmark variant {result['state']}: {exc}", file=sys.stderr)
