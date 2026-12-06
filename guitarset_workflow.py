"""CPU-only, resumable GuitarSet preparation; intentionally no assigned splits."""
from __future__ import annotations

from dataclasses import asdict
import ctypes
import hashlib
import math
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from audio_utils import AudioConfig, atomic_json_save, atomic_torch_save, file_identity, external_path
from dataset import cached_features, feature_cache_path
from guitarset_download import verify_archive
from packed_dataset import sha256
from process_monitor import Monitor, alive, read_json_snapshot, require_space
from synthtab_tools import extract
from workflow_lock import waiting_workflow_lease

TUNING = [40, 45, 50, 55, 59, 64]
QUARANTINE = {'04_BN3-154-E_comp', '04_Jazz1-200-B_comp'}


class AnnotationError(ValueError):
    pass


def cpu_memory():
    if os.name == 'nt':
        class Counters(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in
                ('peak', 'working', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]
        c = Counters(); c.cb = ctypes.sizeof(c)
        api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        api.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        if not api(ctypes.c_void_p(-1), ctypes.byref(c), c.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return c.working
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def resource_check(monitor, root, reserve=100):
    if monitor.stopping():
        raise InterruptedError('Preparation stopped; completed track receipts retained')
    ram = cpu_memory()
    if ram > 6 * 2**30:
        raise MemoryError('CPU preparation exceeds the 6 GiB RAM limit')
    require_space(root, reserve_gib=reserve)
    monitor.update(ram_bytes=ram)


def convert_note_midi(jam, frames, duration, config=AudioConfig(), *, audio_sample_rate=None, rounding_events=None):
    """Pitch rounds half up; JAMS data_source, not array order, owns a string."""
    if type(frames) is not int or frames <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid audio grid')
    labels = torch.full((frames, 6), 25, dtype=torch.long)
    owners, overlaps = set(), []
    def bound(t):
        grid = t * config.sample_rate / config.hop_length
        if abs(grid - round(grid)) < 1e-9:
            grid = round(grid)
        return math.ceil(grid)
    if audio_sample_rate is not None and (type(audio_sample_rate) is not int or audio_sample_rate <= 0):
        raise ValueError('Invalid original audio sample rate')
    try:
        annotations = [a for a in jam['annotations'] if a['namespace'] == 'note_midi']
        for annotation in annotations:
            raw = annotation['annotation_metadata']['data_source']
            if type(raw) not in (str, int) or str(raw) not in tuple(str(i) for i in range(6)):
                raise AnnotationError(f'Invalid string data_source: {raw!r}')
            index = int(raw)
            if index in owners:
                raise AnnotationError(f'Duplicate string data_source: {index}')
            owners.add(index)
            notes = []
            for n in annotation['data']:
                onset, length, pitch = n['time'], n['duration'], n['value']
                if any(type(v) not in (int, float) or not math.isfinite(v) for v in (onset, length, pitch)):
                    raise AnnotationError('Invalid note number')
                offset = onset + length
                fret = math.floor(pitch + .5) - TUNING[index]
                precision_tail = (audio_sample_rate is not None and 0 < offset-duration <= .5/audio_sample_rate
                                  and bound(offset) == bound(duration))
                if onset < 0 or length <= 0 or (offset > duration + 1e-9 and not precision_tail) or not 0 <= fret <= 24:
                    raise AnnotationError(f'Unrepresentable note: string={index}, onset={onset}, offset={offset}, fret={fret}')
                if precision_tail and rounding_events is not None:
                    rounding_events.append(dict(string=index, onset=onset, original_offset=offset,
                        audio_duration=duration, delta_seconds=offset-duration,
                        tolerance_seconds=.5/audio_sample_rate, original_sample_rate=audio_sample_rate,
                        frame_bound=bound(offset), times_modified=False))
                notes.append((onset, offset, fret))
            merged = []
            for start, stop, fret in sorted(notes):
                if merged and start < merged[-1][1]:
                    if fret != merged[-1][2]:
                        raise AnnotationError(f'Conflicting frets on string {index}')
                    overlaps.append(dict(string=index, first=list(merged[-1]), second=[start, stop, fret]))
                    merged[-1] = (merged[-1][0], max(stop, merged[-1][1]), fret)
                else:
                    merged.append((start, stop, fret))
            for start, stop, fret in merged:
                lo, hi = bound(start), bound(stop)
                if lo < 0 or hi > frames:
                    raise AnnotationError('Note interval is outside the spectrogram grid')
                labels[lo:hi, index] = fret
        if owners != set(range(6)):
            raise AnnotationError('Exactly six distinct note_midi strings required')
    except (KeyError, TypeError) as error:
        raise AnnotationError(f'Invalid note_midi structure: {error}') from error
    return labels, overlaps


def identifiers(stem):
    try:
        performer, rest = stem.split('_', 1)
        composition, style = rest.rsplit('_', 1)
        if performer not in ('00','01','02','03','04','05') or style not in ('comp','solo'):
            raise ValueError()
    except ValueError as error:
        raise ValueError(f'Unknown GuitarSet filename: {stem}') from error
    return dict(performer_id=performer, composition_id=composition, performance_style=style)


def prepare_tracks(audio_paths, annotations, folder, monitor, *, reserve_gib=100):
    folder = external_path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    config = AudioConfig()
    receipts = folder / 'receipts'; receipts.mkdir(exist_ok=True)
    cache = folder / 'features'; cache.mkdir(exist_ok=True)
    records, rejected, counts = [], [], torch.zeros(6,26,dtype=torch.long)
    code = sha256(Path(__file__))
    for ordinal, audio in enumerate(sorted(map(Path, audio_paths), key=lambda p: p.name)):
        resource_check(monitor, folder, reserve_gib)
        stem = audio.stem.removesuffix('_mic')
        annotation = annotations.get(stem)
        metadata = identifiers(stem)
        signature = dict(audio=file_identity(audio), annotation=file_identity(annotation) if annotation else None,
                         config=asdict(config), converter=code)
        receipt = receipts / (hashlib.sha256(stem.encode()).hexdigest() + '.json')
        monitor.update(total=len(audio_paths), completed=ordinal, unit='tracks', current_file=str(audio), phase='decode + Log-Mel + note_midi')
        if receipt.exists():
            row = read_json_snapshot(receipt)
            if row['signature'] != signature:
                raise ValueError('Prepared GuitarSet sources/code changed; use another output directory')
            if row['accepted']:
                for kind in ('features', 'labels'):
                    if sha256(row[kind]['path']) != row[kind]['sha256']:
                        raise ValueError('Completed prepared tensor changed')
        else:
            decoded = 0
            with sf.SoundFile(audio) as stream:
                duration = stream.frames / stream.samplerate
                original_sample_rate = stream.samplerate
                if stream.frames <= 0 or stream.channels <= 0:
                    raise ValueError('Empty audio')
                for block in stream.blocks(blocksize=65536, dtype='float32', always_2d=True):
                    resource_check(monitor, folder, reserve_gib)
                    if not np.isfinite(block).all():
                        raise ValueError(f'Nonfinite audio: {audio}')
                    decoded += len(block)
                if decoded != stream.frames:
                    raise ValueError('Incomplete WAV decoding')
            row = dict(signature=signature, audio_path=str(audio), annotation_path=str(annotation) if annotation else None,
                       **metadata, duration_seconds=duration)
            if stem in QUARANTINE or annotation is None:
                row.update(accepted=False, reason='Known annotation timing shift; quarantined without correction' if stem in QUARANTINE else 'Missing JAMS')
            else:
                features = cached_features(audio, cache, config)
                timing_events = []
                try:
                    labels, overlaps = convert_note_midi(read_json_snapshot(annotation), len(features), duration, config,
                        audio_sample_rate=original_sample_rate, rounding_events=timing_events)
                except AnnotationError as error:
                    row.update(accepted=False, reason=str(error))
                else:
                    target = folder / 'labels' / (receipt.stem + '.pt')
                    group = 'guitarset:' + metadata['composition_id']
                    atomic_torch_save(dict(version=1, labels=labels, audio_config=asdict(config), center=True,
                        string_order=[6,5,4,3,2,1], silence_class=25, tuning=TUNING, group_id=group,
                        audio=signature['audio'], annotation=signature['annotation'], source_format='guitarset_note_midi',
                        pitch_rounding='floor(pitch+0.5)', split=None,
                        timestamp_policy='half_original_sample_same_frame_bound_no_time_modification',
                        timestamp_precision_events=timing_events), target)
                    feature_path = feature_cache_path(audio, cache, config)
                    row.update(accepted=True, group_id=group, labels_path=str(target), frames=len(labels),
                               identical_fret_overlaps=overlaps,
                               timestamp_precision_events=timing_events,
                               features=dict(path=str(feature_path), sha256=sha256(feature_path)),
                               labels=dict(path=str(target), sha256=sha256(target)))
            if signature['audio'] != file_identity(audio) or (annotation and signature['annotation'] != file_identity(annotation)):
                raise ValueError('GuitarSet source changed during preparation')
            atomic_json_save(row, receipt)
        if row['accepted']:
            labels = torch.load(row['labels_path'], map_location='cpu', weights_only=True, mmap=True)['labels']
            for string in range(6):
                counts[string] += torch.bincount(labels[:, string], minlength=26)
            records.append(row)
        else:
            rejected.append(row)
        atomic_json_save(dict(complete=False, records=records, rejected=rejected, splits_assigned=False), folder/'progress.json')
        monitor.update(completed=ordinal+1, last_success=stem)
    if not records:
        raise ValueError('No eligible GuitarSet tracks; refusals retained in progress.json')
    result = dict(complete=True, source_format='guitarset_note_midi', splits_assigned=False, records=records,
                  rejected=rejected, audio_config=asdict(config), cache_dir=str(cache), counts=counts.tolist(),
                  silence_ratio=int(counts[:,25].sum())/int(counts.sum()) if counts.sum() else None,
                  total_frames=sum(r['frames'] for r in records), no_training_or_evaluation=True)
    result['timestamp_policy']='half_original_sample_same_frame_bound_no_time_modification'
    atomic_json_save(result, folder/'manifest.json')
    return result


def guitarset_prepare(config, parent):
    root = Path(config['root']); folder = root/'guitarset'
    download_monitor = root/'monitors'/'guitarset_download'/'all'/'status.json'
    parent.update(state='waiting', phase='Waiting for verified GuitarSet archives', total=0)
    while True:
        if parent.stopping():
            raise InterruptedError('Stopped waiting for GuitarSet')
        result = read_json_snapshot(folder/'download_result.json') if (folder/'download_result.json').exists() else {}
        if result.get('complete'):
            break
        status = read_json_snapshot(download_monitor)
        if status['state'] in ('error','stopped') or not alive(status['pid']):
            raise RuntimeError('GuitarSet download failed or disappeared; preparation not started')
        time.sleep(1)
    torch.set_num_threads(1)
    with waiting_workflow_lease(root, 'guitarset_prepare', parent, 'guitarset'):
        from experiment_runner import stage_logs
        source = read_json_snapshot(folder/'source.json')
        by_name = {i['key']: i for i in source['files']}
        for index, name in enumerate(('annotation.zip','audio_mono-mic.zip')):
            directory = parent.directory/name.replace('.','_')
            with Monitor(directory,'guitarset_extract',chunk=name) as child, stage_logs(directory):
                stop=child.stopping; child.stopping=lambda: parent.stopping() or stop()
                verify_archive(folder/name,by_name[name],child)
                extract(folder/name,folder/'source'/('annotation' if index==0 else 'mic'),child,config.get('reserve_gib',100))
        annotations = {}
        for path in (folder/'source'/'annotation').rglob('*.jams'):
            if path.stem in annotations:
                raise ValueError('Ambiguous JAMS mapping')
            annotations[path.stem]=path
        audio = list((folder/'source'/'mic').rglob('*.wav'))
        if not audio or len({p.stem for p in audio}) != len(audio):
            raise ValueError('Empty or ambiguous mic audio inventory')
        needed=sum((math.ceil(sf.info(p).frames*16000/sf.info(p).samplerate)//256+1)*1072 for p in audio)
        require_space(folder,needed,config.get('reserve_gib',100))
        parent.update(total=len(audio),completed=0,unit='tracks',phase='Prepare GuitarSet')
        output = folder/'prepared_precision_v2'
        report=prepare_tracks(audio,annotations,output,parent,reserve_gib=config.get('reserve_gib',100))
        from next_stage_report import guitarset_report, pdf_report
        guitarset_report(output,report)
        sections=read_json_snapshot(output/'image_index.json')
        count=sum(bool(r.get('timestamp_precision_events')) for r in report['records'])
        sections[0]['text'].append(f'Согласованная численная погрешность учтена у {count} записей: максимум половина исходного сэмпла, только одинаковая граница кадров. Времена JAMS и labels не обрезались и не сдвигались. Подробности: timestamp_precision_events в manifest/receipts/labels.')
        pdf_report(output,'GuitarSet preparation v2',sections)
        from dev_training import project_event
        project_event(f"GuitarSet prepared: {len(report['records'])} accepted, {len(report['rejected'])} rejected/quarantined; no splits, training or evaluation.")
