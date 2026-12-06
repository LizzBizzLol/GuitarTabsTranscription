"""Observed, resumable CPU data admission. Never opens a CUDA model."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import stat
import sys
import time
import zipfile

from audio_utils import atomic_json_save, file_identity
from experiment_runner import stage_logs
from process_monitor import Monitor, alive, require_space
from workflow_lock import waiting_workflow_lease
from .annotations import AnnotationError, audit_payloads
from .common import CONFIG, PROJECT, ActiveBudget, digest, fingerprint, pin, read, resource_check, safe_member


def metadata_path(row_path, item, names):
    p = str(row_path).replace('\\', '/')
    exact = f'GOAT/data/{item}/{Path(p).name}'
    if not p or exact not in names:
        raise AnnotationError('missing_metadata_file', p)
    return exact


def annotations(archive, folder, monitor, config):
    names = set(archive.namelist())
    rows = list(csv.DictReader(io.StringIO(archive.read('GOAT/metadata.csv').decode('utf-8-sig'))))
    if len({r['item'] for r in rows}) != len(rows):
        raise ValueError('Duplicate item IDs in metadata')
    accepted, rejected = [], []
    for i, row in enumerate(rows):
        resource_check(monitor, folder, config)
        try:
            if not row['finealigned_midi_path']:
                raise AnnotationError('missing_fine_aligned_midi')
            paths = {key: metadata_path(row[key], row['item'], names) for key in
                     ('gp5_path', 'unaligned_midi_path', 'finealigned_midi_path', 'di_audio_path')}
            for n in range(1, 6):
                paths[f'amp_audio_path_{n}'] = metadata_path(row[f'amp_audio_path_{n}'], row['item'], names)
            payloads = [archive.read(paths[k]) for k in ('gp5_path', 'unaligned_midi_path', 'finealigned_midi_path')]
            notes, tuning, score = audit_payloads(*payloads)
            score_identity = [(str(n['onset_q']), str(n['end_q']), n['string'], n['fret']) for n in score]
            record = dict(item=row['item'], author_split=row['split'], player=row['player'],
                          tuning=tuning, tuning_class=row['tuning_class'], paths=paths,
                          score_fingerprint=fingerprint(dict(tuning=tuning, notes=score_identity)),
                          source_hashes={paths[k]: hashlib.sha256(payload).hexdigest() for k, payload in
                                         zip(('gp5_path', 'unaligned_midi_path', 'finealigned_midi_path'), payloads)},
                          notes=notes, alignment_f_measure_fine=row['alignment_f_measure_fine'])
            atomic_json_save(record, folder / 'items' / row['item'] / 'annotation.json')
            accepted.append(record)
        except AnnotationError as exc:
            rejected.append(dict(item=row['item'], split=row['split'], player=row['player'],
                                 reason=exc.reason, detail=str(exc), all_versions_quarantined=True))
        except Exception as exc:
            rejected.append(dict(item=row['item'], split=row['split'], player=row['player'],
                                 reason='parser_error', detail=f'{type(exc).__name__}: {exc}', all_versions_quarantined=True))
        monitor.update(phase='Annotation correspondence audit', completed=i+1, total=len(rows),
                       unit='items', accepted=len(accepted), quarantined=len(rejected))
    groups = defaultdict(list)
    for record in accepted:
        groups[record['score_fingerprint']].append(record)
    train_groups, removed = [], []
    for key, members in groups.items():
        has_test = any(r['author_split'] == 'test' for r in members)
        for r in members:
            if has_test and r['author_split'] != 'test':
                removed.append(dict(item=r['item'], reason='score_component_touches_author_test'))
        if not has_test:
            train_groups.append(key)
    train_groups.sort(key=lambda k: fingerprint(dict(seed=42, group=k)))
    val_count = math.ceil(.2 * len(train_groups))
    val = set(train_groups[:val_count])
    removed_ids = {r['item'] for r in removed}
    kept = []
    for record in accepted:
        if record['item'] not in removed_ids:
            record['split'] = 'test' if record['author_split'] == 'test' else 'val' if record['score_fingerprint'] in val else 'train'
            kept.append(record)
    report = dict(complete=True, training_admitted=False, items=len(rows), candidates=len(kept),
                  candidate_split=dict(Counter(r['split'] for r in kept)),
                  original_test_items=sum(r['split'] == 'test' for r in rows),
                  candidate_test_items=sum(r['split'] == 'test' for r in kept),
                  rejection_counts=dict(Counter(r['reason'] for r in rejected)),
                  quarantine=rejected, leakage_exclusions=removed,
                  candidates_metadata=[{k: v for k, v in r.items() if k != 'notes'} for r in kept],
                  policy='Exact GP score ownership and pitch-order MIDI event bijection; no inferred string/fret; not yet audio-admitted')
    atomic_json_save(report, folder / 'annotation_audit.json')
    return kept, report


def extract_verified(archive, source, folder, monitor, config):
    """Stream every selected ZIP member through CRC verification before commit."""
    entries = [i for i in archive.infolist() if not i.filename.startswith('__MACOSX/') and not i.is_dir()]
    if len({i.filename for i in entries}) != len(entries):
        raise ValueError('Duplicate archive member names')
    total = sum(i.file_size for i in entries)
    require_space(source, needed=total, reserve_gib=config['reserve_gib'])
    receipts = folder / 'archive_receipts'
    receipts.mkdir(exist_ok=True)
    completed = 0
    outputs = []
    for entry in entries:
        resource_check(monitor, source, config)
        mode = entry.external_attr >> 16
        if stat.S_ISLNK(mode) or entry.flag_bits & 1:
            raise ValueError('Encrypted/symlink ZIP member rejected: ' + entry.filename)
        destination = safe_member(entry.filename, source)
        receipt = receipts / (hashlib.sha256(entry.filename.encode()).hexdigest() + '.json')
        if receipt.exists():
            old = read(receipt)
            if old['crc32'] != entry.CRC or old['bytes'] != entry.file_size or old['member'] != entry.filename:
                raise ValueError('Archive receipt identity changed')
            if not destination.exists() or destination.stat().st_size != old['bytes'] or digest(destination) != old['sha256']:
                raise ValueError('Committed extracted source changed: ' + str(destination))
            outputs.append(old)
            completed += entry.file_size
            continue
        if destination.exists():
            raise ValueError('Unreceipted existing file must be audited, not overwritten: ' + str(destination))
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + '.extracting')
        h = hashlib.sha256()
        size = 0
        with archive.open(entry) as stream, temporary.open('wb') as output:
            while block := stream.read(4*2**20):
                output.write(block)
                h.update(block)
                size += len(block)
                resource_check(monitor, source, config)
                monitor.update(phase='ZIP CRC and extraction', completed=completed+size, total=total,
                               unit='bytes', current_file=entry.filename)
            output.flush()
            os.fsync(output.fileno())
        if size != entry.file_size:
            raise ValueError('Extracted size mismatch')
        os.replace(temporary, destination)
        result = dict(member=entry.filename, path=str(destination), bytes=size, crc32=entry.CRC, sha256=h.hexdigest())
        atomic_json_save(result, receipt)
        outputs.append(result)
        completed += size
    atomic_json_save(dict(complete=True, members=len(outputs), bytes=completed, files=outputs), folder / 'archive_verified.json')


def decode_audio(records, source, folder, monitor, config):
    import numpy as np
    import soundfile as sf
    outputs = []
    total = len(records)*6
    for record in records:
        for version, key in [('di', 'di_audio_path')] + [(f'amp_{n}', f'amp_audio_path_{n}') for n in range(1, 6)]:
            resource_check(monitor, folder, config)
            path = safe_member(record['paths'][key], source)
            receipt = folder / 'items' / record['item'] / (version + '_audio_verified.json')
            if receipt.exists():
                old = read(receipt)
                if old['source_identity'] != file_identity(path):
                    raise ValueError('Decoded source changed')
                outputs.append(old)
                continue
            h = hashlib.sha256()
            frames = 0
            with sf.SoundFile(path) as stream:
                sr, channels, expected = stream.samplerate, stream.channels, len(stream)
                for block in stream.blocks(blocksize=65536, dtype='float32', always_2d=True):
                    if not np.isfinite(block).all():
                        raise ValueError('Nonfinite decoded audio: ' + str(path))
                    h.update(np.ascontiguousarray(block.astype('<f4', copy=False)).tobytes())
                    frames += len(block)
                    resource_check(monitor, folder, config)
            if frames != expected or frames <= 0 or channels != 1 or sr <= 0:
                raise ValueError('Audio layout does not match mono input contract: ' + str(path))
            if max(n['offset'] for n in record['notes']) > frames/sr + .5/sr:
                raise AnnotationError('aligned_notes_exceed_audio', str(path))
            value = dict(item=record['item'], version=version, source_identity=file_identity(path),
                         sample_rate=sr, channels=channels, frames=frames, pcm_sha256=h.hexdigest())
            atomic_json_save(value, receipt)
            outputs.append(value)
            monitor.update(phase='Full audio decoding', completed=len(outputs), total=total, unit='recordings')
    atomic_json_save(dict(complete=True, audio=outputs), folder / 'audio_verified.json')
    return outputs


def run(config, monitor, *, inspect_only=False):
    root = Path(config['data_root'])
    folder = root / 'goat' / config['experiment_id']
    source = root / 'goat/source_v1'
    folder.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, config['dependencies'])
    import importlib.metadata
    dependencies = {n: importlib.metadata.version(n) for n in ('PyGuitarPro', 'mido', 'attrs', 'packaging')}
    register = dict(config=config, dependencies=dependencies,
                    existing_code={str(PROJECT/n): digest(PROJECT/n) for n in ('models.py', 'audio_utils.py', 'train_utils.py', 'dataset.py')},
                    preparation_code={str(p): digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
    pin(folder / 'registration.json', register)
    ActiveBudget(folder / 'gpu_budget_72h.json')
    archive_path = Path(config['archive'])
    source_id = file_identity(archive_path)
    if inspect_only:
        monitor.update(phase='Read-only annotation inspection', completed=0, total=172)
        with zipfile.ZipFile(archive_path) as archive:
            _, report = annotations(archive, folder, monitor, config)
        return report
    monitor.update(phase='Hash source archive', completed=0, total=archive_path.stat().st_size, unit='bytes')
    h = hashlib.sha256()
    n = 0
    with archive_path.open('rb') as stream:
        while block := stream.read(8*2**20):
            resource_check(monitor, folder, config)
            h.update(block)
            n += len(block)
            monitor.update(completed=n)
    pin(folder / 'archive_identity.json', dict(source_identity=source_id, sha256=h.hexdigest()))
    with zipfile.ZipFile(archive_path) as archive:
        extract_verified(archive, source, folder, monitor, config)
        records, report = annotations(archive, folder, monitor, config)
    if file_identity(archive_path) != source_id:
        raise ValueError('Archive changed during verification')
    parts = report['candidate_split']
    if any(parts.get(s, 0) == 0 for s in ('train', 'val', 'test')):
        blocked = dict(complete=True, admitted=False, stage='annotation_correspondence',
                       reason='No nonempty verified Train/Val/Test after exact annotation correspondence audit',
                       candidate_split=parts, quarantine=report['rejection_counts'], gpu_hours_used=0,
                       next_action='Review source annotations; no inference, pilot or training is authorized on unproven labels.')
        atomic_json_save(blocked, folder / 'data_admission.json')
        monitor.event('data_admission_blocked', **blocked)
        monitor.update(phase='Blocked: no verified annotation split', completed=len(records), total=172)
        return blocked
    audio = decode_audio(records, source, folder, monitor, config)
    # Duplicate PCM components must be merged before any training manifest is admitted.
    result = dict(complete=True, admitted=False, stage='audio_and_annotation_audit_complete',
                  reason='Pending cross-item PCM duplicate grouping, label conversion and visual annotation review',
                  candidate_split=parts, recordings=len(audio), gpu_hours_used=0)
    atomic_json_save(result, folder / 'data_admission.json')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(CONFIG))
    parser.add_argument('--inspect-only', action='store_true')
    parser.add_argument('--stop', action='store_true')
    args = parser.parse_args()
    config = read(args.config)
    directory = Path(config['data_root']) / 'monitors/goat_mamba/all'
    directory.mkdir(parents=True, exist_ok=True)
    if args.stop:
        (directory / 'stop.request').touch()
        return
    if (directory / 'status.json').exists():
        old = read(directory / 'status.json')
        if old['state'] in ('running', 'waiting') and alive(old['pid']):
            raise ValueError('GOAT preparation already running')
    with Monitor(directory, 'goat_mamba_prepare', gpu_limit_hours=72) as monitor, stage_logs(directory):
        with waiting_workflow_lease(config['data_root'], 'goat_mamba_prepare', monitor):
            result = run(config, monitor, inspect_only=args.inspect_only)
            print(result if not args.inspect_only else {k: v for k, v in result.items() if k not in ('quarantine', 'candidates_metadata')})


if __name__ == '__main__':
    main()
