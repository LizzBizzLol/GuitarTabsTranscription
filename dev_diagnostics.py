"""Read-only Dev audit, per-string evaluation and fixed-class occlusion."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

import models
from audio_utils import atomic_json_save, file_identity, load_log_mel
from dataset import STRING_ORDER, jams_to_labels
from experiment_runner import MODEL_ORDER, chunk_datasets, seed_all, stage_logs
from packed_dataset import PackedDataset, sha256, source_identities
from process_monitor import Monitor, read_json_snapshot, require_space
from profile_workflow import memory_sample
from review_synthtab import composition_fingerprint
from train_utils import GuitarTabLoss
from visualizer import extract_feature_maps


def confusion_metrics(confusion):
    """Rows are targets, columns predictions. Wrong active frets are FP and FN."""
    c = torch.as_tensor(confusion, dtype=torch.long)
    if c.shape != (6, 26, 26) or (c < 0).any():
        raise ValueError('Expected six nonnegative 26x26 confusion matrices')
    def counts(m):
        tp = int(m.diag()[:25].sum())
        wrong = int(m[:25, :25].sum()) - tp
        missed, false = int(m[:25, 25].sum()), int(m[25, :25].sum())
        fp, fn = wrong + false, wrong + missed
        return dict(tp=tp, fp=fp, fn=fn, wrong_fret=wrong, missed_note=missed,
                    false_note=false, true_silence=int(m[25, 25]),
                    precision=tp / (tp + fp) if tp + fp else 0.,
                    recall=tp / (tp + fn) if tp + fn else 0.,
                    active_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                    non_silent_accuracy=tp / int(m[:25].sum()) if m[:25].sum() else 0.)
    return dict(strings=[dict(string=s, **counts(m)) for s, m in zip(STRING_ORDER, c)],
                aggregate=counts(c.sum(0)), confusion=c.tolist(),
                target_counts=c.sum(2).tolist(), prediction_counts=c.sum(1).tolist())


@contextmanager
def read_only_eval(model):
    """Preserve heterogeneous module modes, RNG and all BN/parameter tensors."""
    modes = [(m, m.training) for m in model.modules()]
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    py, np_rng, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        changed = any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
        for m, mode in modes:
            m.training = mode
        random.setstate(py)
        np.random.set_state(np_rng)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        if changed:
            raise ValueError('Read-only evaluation changed model parameters or buffers')


def occlusion(model, frame):
    if frame.shape != (1, 1, 256):
        raise ValueError('Occlusion requires one [1,1,256] frame')
    with read_only_eval(model):
        base = model(frame)[0]
        classes = base.argmax(-1)
        variants = frame.expand(32, -1, -1).clone()
        for band in range(32):
            variants[band, :, 8 * band:8 * (band + 1)] = -5
        altered = model(variants)
        original = base.gather(1, classes[:, None]).squeeze(1)
        masked = altered.gather(2, classes[None, :, None].expand(32, -1, -1)).squeeze(2)
        influence = (original[None, :] - masked).T
        if not torch.isfinite(influence).all():
            raise ValueError('Nonfinite occlusion influence')
        return dict(classes=classes.cpu().tolist(), baseline_logits=original.cpu().tolist(),
                    delta_logit=influence.cpu().tolist(),
                    bands=[[i * 8, (i + 1) * 8] for i in range(32)],
                    fill=-5, definition='original logit - masked logit; fixed original predicted class')


def source_audit(source, packed, monitor):
    owners, audio_hashes, notes = {}, defaultdict(list), defaultdict(list)
    stats, tracks = {}, []
    total = sum(len(d.records) for d in source.values())
    done = 0
    for split, dataset in source.items():
        counts = torch.zeros(6, 26, dtype=torch.long)
        timbres = defaultdict(lambda: dict(tracks=0, frames=0, groups=[]))
        for track, record in enumerate(dataset.records):
            check_stop(monitor)
            monitor.update(total=total, completed=done, unit='tracks', current_file=record.audio_path,
                           phase='JAMS + lossless packed comparison')
            previous = owners.setdefault(record.group_id, split)
            if previous != split:
                raise ValueError('Train/Val composition leakage')
            features, labels = dataset._load_track(track)
            jam = dataset._annotations[track]['path']
            rebuilt, tuning = jams_to_labels(jam, len(labels), dataset.config)
            if not torch.equal(rebuilt, labels):
                raise ValueError(f'JAMS/grid mismatch: {jam}')
            for start in range(0, len(labels), 4096):
                check_stop(monitor)
                end = min(start + 4096, len(labels))
                rows = packed[split].__getitems__(list(range(dataset._offsets[track] + start,
                                                           dataset._offsets[track] + end)))
                f, y = torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows])
                if not torch.equal(f[:, 0], features[start:end]) or not torch.equal(y, labels[start:end]):
                    raise ValueError(f'Packed values differ: {record.audio_path}')
            for string in range(6):
                counts[string] += torch.bincount(labels[:, string], minlength=26)
            audio_hash = sha256(record.audio_path)
            fingerprint, active = composition_fingerprint(read_json_snapshot(jam))
            audio_hashes[audio_hash].append(dict(split=split, audio=record.audio_path))
            if active:
                notes[fingerprint].append(dict(split=split, group=record.group_id, annotation=jam))
            relative = Path(record.audio_path).parts
            timbre = relative[relative.index('SynthTab_Dev') + 2] if 'SynthTab_Dev' in relative else Path(record.audio_path).parent.name
            t = timbres[timbre]
            t['tracks'] += 1
            t['frames'] += len(labels)
            t['groups'].append(record.group_id)
            transitions = int((labels[1:] != labels[:-1]).any(1).sum())
            info = sf.info(record.audio_path)
            tracks.append(dict(split=split, audio=record.audio_path, annotation=jam, group=record.group_id,
                               frames=len(labels), tuning=tuning, transitions=transitions,
                               duration_seconds=info.frames / info.samplerate,
                               sample_rate=info.samplerate, channels=info.channels))
            done += 1
            monitor.update(completed=done, **memory_fields())
        stats[split] = dict(tracks=len(dataset.records), groups=len(dataset.group_ids), frames=len(dataset),
                            counts=counts.tolist(), silence_ratio=float(counts[:, 25].sum()) / counts.sum().item(),
                            timbres=dict(timbres), duration_seconds=sum(t['duration_seconds'] for t in tracks if t['split']==split))
    duplicates = dict(audio=[v for v in audio_hashes.values() if len(v) > 1],
                      annotations=[v for v in notes.values() if len(v) > 1])
    for category in duplicates.values():
        if any(len({r['split'] for r in items}) > 1 for items in category):
            raise ValueError('Exact duplicate crosses Train/Val')
    return dict(stats=stats, tracks=tracks, duplicates=duplicates,
                exact_labels_and_packed=True, string_order=list(STRING_ORDER),
                grid=dict(hop_seconds=.016, window_seconds=.128, center=True, interval='[onset, offset)'),
                test_used=False)


def memory_fields():
    values = memory_sample()
    return dict(ram_bytes=values['ram_bytes'], gpu_memory_bytes=values['gpu_peak_bytes'],
                free_gpu_bytes=values['gpu_free_bytes'])


def check_stop(monitor):
    if monitor.stopping():
        raise InterruptedError('Diagnostics stopped; saved completed tasks retained')


def checkpoint_model(path, name, signatures, last=False):
    state = torch.load(path, weights_only=True, map_location='cpu')
    model = getattr(models, name)()
    if (state['training_config']['model'] != repr(model) or
            any(state['training_config'][s] != signatures[s] for s in ('train', 'val'))):
        raise ValueError(f'Incompatible checkpoint/data: {path}')
    if state['next_batch'] != 0 or len(state['history']) != state['epoch'] or not 1 <= state['epoch'] <= 5:
        raise ValueError('Checkpoint is not a completed epoch')
    if last and state['epoch'] != 5:
        raise ValueError('Last checkpoint has not completed five epochs')
    model.load_state_dict(state['model_state_dict'], strict=True)
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError('Nonfinite saved parameters')
    return model, state


def evaluate_strings(model, dataset, device, monitor, expected):
    confusion = torch.zeros(6, 26, 26, dtype=torch.long)
    loss_sum, done = 0., 0
    model.to(device)
    criterion = GuitarTabLoss(.1).to(device)
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0, generator=generator)
    started = time.perf_counter()
    with read_only_eval(model):
        for f, y in loader:
            check_stop(monitor)
            logits = model(f.to(device))
            loss_sum += float(criterion(logits, y.to(device))) * len(y)
            pred = logits.argmax(-1).cpu()
            for string in range(6):
                confusion[string] += torch.bincount(y[:, string] * 26 + pred[:, string], minlength=676).reshape(26, 26)
            done += len(y)
            monitor.update(total=len(dataset), completed=done, unit='frames', **memory_fields())
    result = confusion_metrics(confusion)
    result.update(examples=done, loss=loss_sum / done, seconds=time.perf_counter() - started)
    for key in ('active_f1', 'non_silent_accuracy'):
        if not math.isclose(result['aggregate'][key], expected[key], abs_tol=1e-12):
            raise ValueError(f'Saved/recomputed Val metric differs: {key}')
    if not math.isclose(result['loss'], expected['loss'], rel_tol=2e-5, abs_tol=2e-5):
        raise ValueError('Saved/recomputed loss differs')
    return result


def frame_examples(source, packed, definitions, monitor):
    data, result = source['val'], []
    records = {str(Path(r.audio_path).resolve()): (i, r) for i, r in enumerate(data.records)}
    for item in definitions:
        check_stop(monitor)
        if item.get('split') != 'val':
            raise ValueError('Examples must belong to Val')
        track, record = records[str(Path(item['audio_path']).resolve())]
        if record.group_id != item['group_id']:
            raise ValueError('Example group mismatch')
        features, labels = data._load_track(track)
        frame = item['frame']
        if not 0 <= frame < len(labels) or not (labels[frame] != 25).any():
            raise ValueError('Expected a sounding fixed frame')
        fresh = load_log_mel(record.audio_path, data.config)
        if not torch.equal(fresh, features):
            raise ValueError('Fresh Log-Mel differs from cached features')
        lo, hi = max(0, frame - 8), min(len(labels), frame + 9)
        indices = list(range(data._offsets[track] + lo, data._offsets[track] + hi))
        samples = packed['val'].__getitems__(indices)
        f, y = torch.stack([s[0] for s in samples]), torch.stack([s[1] for s in samples])
        if f.shape != (hi - lo, 1, 256) or y.shape != (hi - lo, 6):
            raise ValueError('Wrong dataset/frame shape')
        result.append(dict(metadata=item, frames=list(range(lo, hi)), times=[i * .016 for i in range(lo, hi)],
                           center_index=frame - lo, features=f[:, 0].tolist(), targets=y.tolist()))
        monitor.update(total=len(definitions), completed=len(result), unit='tracks', current_file=record.audio_path)
    return result


def inspect_examples(model, examples, device, monitor):
    model.to(device)
    output = []
    if len(model.heads) != 6 or len({id(h) for h in model.heads}) != 6 or any(h.out_features != 26 for h in model.heads):
        raise ValueError('Expected six independent 26-class heads')
    with read_only_eval(model):
        for i, item in enumerate(examples):
            check_stop(monitor)
            frames = torch.tensor(item['features'], dtype=torch.float32).unsqueeze(1).to(device)
            logits = model(frames)
            if logits.shape != (len(frames), 6, 26) or not torch.isfinite(logits).all():
                raise ValueError('Forward interface failure')
            # eval must be independent of other examples in the batch.
            individual = torch.cat([model(f[None]) for f in frames])
            if not torch.allclose(logits, individual, atol=2e-5, rtol=2e-5):
                raise ValueError('Unexpected cross-example dependence in eval')
            center = frames[item['center_index']:item['center_index'] + 1]
            maps = extract_feature_maps(model, center)
            output.append(dict(metadata=item['metadata'], frames=item['frames'], times=item['times'],
                               center_index=item['center_index'], targets=item['targets'],
                               predictions=logits.argmax(-1).cpu().tolist(), occlusion=occlusion(model, center),
                               activations={name: values[0].tolist() for name, values in maps.items()}))
            monitor.update(total=len(examples), completed=i + 1, unit='tracks', **memory_fields())
    return dict(independent_heads=True, eval_batch_equivalent=True, modes_rng_bn_preserved=True, examples=output)


def run_cached_task(folder, name, monitor, function):
    """Publish receipt last; interrupted tasks repeat, completed results are hashed."""
    check_stop(monitor)
    path, receipt = folder / f'{name}.json', folder / f'{name}.receipt.json'
    if receipt.exists():
        saved = read_json_snapshot(receipt)
        if not path.exists() or sha256(path) != saved['sha256']:
            raise ValueError(f'Completed diagnostic result changed: {name}')
        monitor.update(completed=1, total=1, last_success='reused verified result')
        return read_json_snapshot(path)
    check_stop(monitor)
    value = function()
    check_stop(monitor)
    atomic_json_save(value, path)
    atomic_json_save(dict(sha256=sha256(path)), receipt)
    return value


def dev_diagnostics(config, parent, experiment_id, attempt_id=None):
    if experiment_id is None or Path(experiment_id).name != experiment_id or experiment_id in ('.', '..'):
        raise ValueError('A path-safe experiment_id is required')
    attempt = attempt_id or time.strftime('%Y%m%d-%H%M%S')
    if Path(attempt).name != attempt or attempt in ('.', '..'):
        raise ValueError('A path-safe attempt_id is required')
    root = Path(config['root'])
    require_space(root, reserve_gib=config.get('reserve_gib', 100))
    experiment = root / 'dev' / 'experiments' / experiment_id
    folder = root / 'dev' / 'diagnostics' / attempt
    folder.mkdir(parents=True, exist_ok=True)
    report = read_json_snapshot(experiment / 'report.json')
    metadata = read_json_snapshot(experiment / 'experiment.json')
    if not report.get('complete') or [r['model'] for r in report['reports']] != list(MODEL_ORDER):
        raise ValueError('Completed four-model Dev experiment is required')
    if config != metadata['config'] or file_identity(config['chunks'][0]['manifest']) != metadata['manifest']:
        raise ValueError('Training configuration or manifest changed')
    # CLI additions are allowed; inference and preprocessing code must match the experiment.
    for name in ('models.py', 'dataset.py', 'packed_dataset.py', 'audio_utils.py', 'train_utils.py', 'visualizer.py'):
        if sha256(Path(__file__).parent / name) != metadata['code'][name]:
            raise ValueError(f'Trained inference/preprocessing code changed: {name}')
    parent.update(phase='Initialize Train/Val and verify packed shards', total=0)
    source = chunk_datasets(config['chunks'][0], config, include_test=False)
    data = {}
    try:
        for split in ('train', 'val'):
            data[split] = PackedDataset(source[split], root / 'dev' / 'packed' / split / 'manifest.json')
            if data[split].checkpoint_signature != metadata['signatures'][split]:
                raise ValueError('Training dataset signature changed')
        checkpoints = {f'{name}/{kind}': dict(path=str(experiment / name / f'{kind}_checkpoint.pt'),
                                            sha256=sha256(experiment / name / f'{kind}_checkpoint.pt'))
                       for name in MODEL_ORDER for kind in ('best', 'last')}
        identity = dict(config=config, experiment=file_identity(experiment / 'experiment.json'),
                        report_sha=sha256(experiment / 'report.json'),
                        checkpoints=checkpoints, sources={s: source_identities(d) for s, d in source.items()},
                        examples_sha=sha256(config['artifact_examples']),
                        code={n: sha256(Path(__file__).parent / n) for n in
                              ('dev_diagnostics.py', 'dev_diagnostic_report.py', 'dev_diagnostic_sources.json')},
                        packed={s: file_identity(d.path) for s, d in data.items()})
        identity_path = folder / 'identity.json'
        if identity_path.exists() and read_json_snapshot(identity_path) != identity:
            raise ValueError('Diagnostic code/settings/data changed: use a new attempt_id')
        atomic_json_save(identity, identity_path)
        seed_all(42)
        jobs = ['source_audit', 'frames'] + [f'{n}_{k}' for n in MODEL_ORDER for k in ('best', 'last')] + ['report']
        results = {}
        for ordinal, job in enumerate(jobs):
            check_stop(parent)
            parent.update(total=len(jobs), completed=ordinal, unit='stages', phase=job, last_success=job)
            for dataset in data.values():
                dataset.assert_unchanged()
            directory = parent.directory / attempt / job
            with Monitor(directory, 'dev_diagnostic_task', phase=job) as child, stage_logs(directory):
                local_stop = child.stopping
                child.stopping = lambda: parent.stopping() or local_stop()
                if job == 'source_audit':
                    results[job] = run_cached_task(folder, job, child, lambda: source_audit(source, data, child))
                elif job == 'frames':
                    results[job] = run_cached_task(folder, job, child,
                        lambda: frame_examples(source, data, read_json_snapshot(config['artifact_examples']), child))
                elif job == 'report':
                    from dev_diagnostic_report import build_report
                    results[job] = build_report(folder, report, results, child)
                else:
                    name, kind = job.rsplit('_', 1)
                    child.update(model=name, phase=kind, device=config['device'])
                    path = Path(checkpoints[f'{name}/{kind}']['path'])
                    def evaluate():
                        model, state = checkpoint_model(path, name, metadata['signatures'], kind == 'last')
                        metrics = evaluate_strings(model, data['val'], config['device'], child, state['history'][-1]['validation'])
                        examples = inspect_examples(model, results['frames'], config['device'], child)
                        return dict(model=name, kind=kind, epoch=state['epoch'], metrics=metrics, **examples)
                    results[job] = run_cached_task(folder, job, child, evaluate)
                child.event('task_complete', task=job)
            parent.update(completed=ordinal + 1)
        for saved in checkpoints.values():
            if sha256(saved['path']) != saved['sha256']:
                raise ValueError('Checkpoint changed during read-only diagnostics')
        for dataset in data.values():
            dataset.assert_unchanged()
        atomic_json_save(dict(complete=True, test_used=False, attempt=attempt, experiment=experiment_id,
                              tasks=jobs, report=results['report']), folder / 'result.json')
        parent.event('diagnostics_complete', output=str(folder))
        from dev_training import project_event
        project_event(f'Dev diagnostics {attempt} completed; outputs {folder}; no training or Test.')
    finally:
        for dataset in data.values():
            dataset.close()
