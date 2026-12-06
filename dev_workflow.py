"""Official SynthTab Dev download, integrity verification and isolated preparation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.error
import zipfile

import numpy as np
import soundfile as sf
import torch

from audio_utils import atomic_json_save, file_identity
from box_source import RemoteZipReader, resolve_public_box
from dataset import jams_to_labels, split_for_group
from experiment_runner import load_config, stage_logs
from process_monitor import Monitor, require_space
from review_synthtab import composition_fingerprint
from synthtab_tools import archive_members, crc_stream, download, extract, prepare
from workflow_lock import workflow_lease

OFFICIAL = 'https://rochester.app.box.com/v/SynthTab-Dev'


def retry_network(action, monitor, attempts=4):
    for attempt in range(attempts):
        if monitor.stopping():
            raise InterruptedError('Stop requested')
        try:
            return action()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            monitor.event('network_retry', attempt=attempt+1, error=str(exc))
            if attempt+1 == attempts:
                raise
            for _ in range(5*(attempt+1)):
                if monitor.stopping():
                    raise InterruptedError('Stop requested')
                time.sleep(1)


def annotation_index(destination):
    """Index exact instrumental-part names only; ambiguous candidates are errors."""
    index = defaultdict(set)
    for path in Path(destination).rglob('*.jams'):
        index[path.parent.name].add(path)
        index[path.stem].add(path)
    return index


def match_annotation(audio, destination, index):
    import re
    for parent in audio.parents:
        if parent == Path(destination).parent:
            break
        candidates = index.get(parent.name, set())
        if candidates:
            if len(candidates) != 1:
                raise ValueError(f'Ambiguous annotation for {audio}: {sorted(map(str,candidates))}')
            return next(iter(candidates)), re.split(r'__\d+', parent.name, maxsplit=1)[0]
    raise ValueError(f'Missing JAMS for {audio}')


def verify_dev(archive_path, destination, monitor, *, allow_missing=False):
    index = annotation_index(destination)
    tracks, rejected, missing = [], [], []
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive_members(archive)
        monitor.update(total=2*sum(i.file_size for i,_ in entries), completed=0, phase='crc', unit='bytes')
        for info,name in entries:
            for stream in (archive.open(info), (Path(destination)/name).open('rb')):
                with stream:
                    crc,size = crc_stream(stream,monitor,current_file=name)
                if (crc,size) != (info.CRC,info.file_size):
                    raise ValueError(f'CRC mismatch: {name}')
        audio = sorted(Path(destination).rglob('*.flac'))
        if not audio or not index:
            raise ValueError('Official Dev archive lacks FLAC or JAMS')
        monitor.update(total=len(audio),completed=0,phase='decode',unit='tracks')
        for i,path in enumerate(audio):
            if monitor.stopping():
                raise InterruptedError('Stop requested')
            decoded = 0
            with sf.SoundFile(path) as stream:
                frames,rate = stream.frames,stream.samplerate
                for block in stream.blocks(blocksize=65536,dtype='float32',always_2d=True):
                    if monitor.stopping():
                        raise InterruptedError('Stop requested')
                    if not np.isfinite(block).all():
                        raise ValueError(f'Non-finite audio: {path}')
                    decoded += len(block)
            if decoded != frames or not frames:
                raise ValueError(f'Incomplete decode: {path}')
            try:
                jams,group = match_annotation(path,destination,index)
            except ValueError as exc:
                if not str(exc).startswith('Missing JAMS'):
                    raise
                missing.append(dict(audio_path=str(path),reason=str(exc),category='missing_jams'))
                monitor.event('annotation_missing',audio=str(path),reason=str(exc))
                monitor.update(completed=i+1,current_file=str(path),last_success=str(path))
                continue
            num_frames = math.ceil(frames*16000/rate)//256+1
            item = dict(audio=file_identity(path),jams=file_identity(jams),group_id=group,
                        frames=num_frames,duration=frames/rate)
            try:
                jams_to_labels(jams,num_frames)
                tracks.append(item)
            except ValueError as exc:
                rejected.append(dict(audio_path=str(path),jams_path=str(jams),reason=str(exc)))
                monitor.event('annotation_rejected',audio=str(path),reason=str(exc))
            monitor.update(completed=i+1,current_file=str(path),last_success=str(path))
    result = dict(archive=file_identity(archive_path),destination=str(destination),complete=not missing or allow_missing,
                  files=len(entries),flac=len(audio),decoded_flac=len(audio),tracks=tracks,rejected=rejected+missing,
                  missing_annotations=missing,allow_missing_annotations=allow_missing,
                  estimated_cache_bytes=sum(t['frames']*1072 for t in tracks))
    atomic_json_save(result,monitor.directory/'verification.json')
    if missing and not allow_missing:
        raise ValueError(f'{len(missing)} FLAC lack JAMS; all audio decoded, preparation blocked pending explicit exclusion approval')
    return result


def aliases_and_overlap(report, config, monitor):
    """Unify identical parts conservatively and preserve all existing Full splits."""
    buckets = defaultdict(set)
    full_splits = {}
    for chunk in config['chunks']:
        path = Path(chunk['manifest'])
        if not path.exists():
            continue
        records = json.loads(path.read_text(encoding='utf-8'))['records']
        monitor.update(total=len(records),completed=0,unit='tracks',current_file=chunk['id'])
        for i,record in enumerate(records):
            if monitor.stopping():
                raise InterruptedError('Stop requested')
            group = record['group_id']
            previous = full_splits.setdefault(group,record['split'])
            if previous != record['split']:
                raise ValueError('Existing Full group leakage')
            payload = torch.load(record['labels_path'],mmap=True,weights_only=True)
            annotation = payload['annotation']
            if file_identity(annotation['path']) != annotation:
                raise ValueError('Full annotation changed')
            fingerprint,active = composition_fingerprint(json.loads(Path(annotation['path']).read_text(encoding='utf-8-sig')))
            if active:
                buckets[fingerprint].add(group)
            monitor.update(completed=i+1,current_file=annotation['path'])
    dev_groups = set()
    for track in report['tracks']:
        group = config.get('group_aliases',{}).get(track['group_id'],track['group_id'])
        track['canonical_group'] = group
        dev_groups.add(group)
        fingerprint,active = composition_fingerprint(json.loads(Path(track['jams']['path']).read_text(encoding='utf-8-sig')))
        if active:
            buckets[fingerprint].add(group)
    # Union-find handles transitive identity across different instrumental parts.
    parent = {}
    def find(x):
        parent.setdefault(x,x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    for groups in buckets.values():
        groups = sorted(groups)
        for group in groups[1:]:
            parent[find(group)] = find(groups[0])
    components = defaultdict(set)
    for group in set(parent)|dev_groups:
        components[find(group)].add(group)
    aliases,overlap,conflicts = {},[],[]
    for groups in components.values():
        existing = sorted(groups & set(full_splits))
        touched = groups & dev_groups
        if not touched:
            continue
        if len({full_splits[g] for g in existing}) > 1:
            conflicts.append(sorted(groups))
            continue
        canonical = existing[0] if existing else min(groups)
        if existing and split_for_group(canonical) != full_splits[canonical]:
            raise ValueError('Full split differs from stable seed-42 split; cannot preserve it implicitly')
        for track in report['tracks']:
            if track['canonical_group'] in groups:
                aliases[track['group_id']] = canonical
        if existing:
            overlap.append(dict(dev_groups=sorted(touched),full_groups=existing,split=full_splits[existing[0]]))
    result = dict(aliases=aliases,overlap=overlap,cross_split_conflicts=conflicts,
                  policy='Exact part identity conservatively unifies compositions; existing Full splits unchanged')
    atomic_json_save(result,monitor.directory/'overlap.json')
    if conflicts:
        raise ValueError('Exact duplicate parts cross existing Full splits; see overlap.json before preparation')
    return aliases


def statistics(manifest, report, output, monitor):
    counts = torch.zeros((6,26),dtype=torch.long)
    splits = Counter()
    groups = defaultdict(set)
    timbres = Counter()
    samples = []
    monitor.update(total=len(manifest['records']),completed=0,unit='tracks')
    for i,record in enumerate(manifest['records']):
        if monitor.stopping():
            raise InterruptedError('Stop requested')
        labels = torch.load(record['labels_path'],mmap=True,weights_only=True)['labels']
        for string in range(6):
            counts[string] += torch.bincount(labels[:,string],minlength=26)
        splits[record['split']] += len(labels)
        groups[record['split']].add(record['group_id'])
        timbres[Path(record['audio_path']).stem] += 1
        if record['split'] == 'val' and len(samples)<3:
            active = (labels != 25).any(dim=1).nonzero()
            if len(active):
                samples.append(dict(audio_path=record['audio_path'],labels_path=record['labels_path'],
                                    group_id=record['group_id'],frame=int(active[0]),split='val'))
        monitor.update(completed=i+1,current_file=record['audio_path'])
    for a in groups:
        for b in groups:
            if a!=b and groups[a]&groups[b]:
                raise ValueError('Dev split leakage')
    result = dict(complete=True,eligible_tracks=len(manifest['records']),rejected=report['rejected'],
                  duration_seconds=sum(t['duration'] for t in report['tracks']),frames_by_split=dict(splits),
                  groups_by_split={k:len(v) for k,v in groups.items()},timbres=dict(timbres),
                  string_order=[6,5,4,3,2,1],class_counts=counts.tolist(),
                  silence_ratio=float(counts[:,25].sum()/counts.sum()),
                  estimated_cache_bytes=report['estimated_cache_bytes'],validation_examples=samples,
                  balanced_claim='Not assumed; inspect empirical per-string class counts',
                  test_policy='Only annotation statistics; no Test predictions or model selection')
    atomic_json_save(result,output/'statistics.json')
    atomic_json_save(samples,output/'validation_examples.json')
    render_statistics(result,output)
    return result


def render_statistics(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    counts=np.asarray(result['class_counts'],dtype=np.float64)
    fractions=counts/np.maximum(1,counts.sum(axis=1,keepdims=True))
    fig,ax=plt.subplots(figsize=(12,4),layout='constrained')
    image=ax.imshow(fractions,aspect='auto',interpolation='nearest',cmap='viridis')
    ax.set(title='SynthTab Dev | empirical label distribution',xlabel='Fret class (25 = silence)',
           ylabel='String',yticks=range(6),yticklabels=result['string_order'])
    fig.colorbar(image,ax=ax,label='Fraction within string')
    fig.savefig(output/'class_distribution.png',dpi=160)
    plt.close(fig)
    text=f'''# SynthTab Dev: подготовка

Допущено {result['eligible_tracks']} записей, отказов {len(result['rejected'])}.
Длительность допустимого аудио: {result['duration_seconds']/3600:.2f} ч.
Кадры по split: {result['frames_by_split']}. Группы: {result['groups_by_split']}.
Тишина среди позиций струна/кадр: {result['silence_ratio']:.1%}.
Спектрограммы и labels: около {result['estimated_cache_bytes']/2**30:.2f} ГиБ.
Тембры (число аудиофайлов): {result['timbres']}.

Сбалансированность не предполагается: ниже реальное распределение классов,
в statistics.json — абсолютные числа. Баланс по ладам, струнам и тембрам
не означает одинаковое число каждого класса, особенно тишины.

![Распределение разметки](class_distribution.png)

Отказы исключаются целыми треками; ноты не исправлены. Пересечения с Full
записаны в monitors/dev_audit/synthtab_dev/overlap.json. Test не оценивался:
его labels использованы только для описания состава, не для подбора модели.
Фиксированные звучащие Val-примеры: validation_examples.json.
Основное обучение ещё не запускалось.
'''
    (output/'DEV_REPORT.md').write_text(text,encoding='utf-8')


def run(config, *, verify_only=False, allow_missing=False):
    root = Path(config['root'])
    folder = root/'dev'
    folder.mkdir(parents=True,exist_ok=True)
    monitors = root/'monitors'
    def stage(name,action):
        (monitors/name/'synthtab_dev').mkdir(parents=True,exist_ok=True)
        with stage_logs(monitors/name/'synthtab_dev'), Monitor(monitors/name/'synthtab_dev',name,chunk='SynthTab Dev') as monitor:
            return action(monitor)
    def get_archive(monitor):
        metadata,url,_ = retry_network(lambda: resolve_public_box(OFFICIAL),monitor)
        if metadata['name'] != 'SynthTab_Dev.zip':
            raise ValueError('Unexpected official Dev archive')
        def catalog():
            with zipfile.ZipFile(RemoteZipReader(url,metadata['size'])) as archive:
                entries=archive_members(archive)
                return dict(files=len(entries),unpacked_bytes=sum(i.file_size for i,_ in entries),
                            extensions=dict(Counter(Path(n).suffix for _,n in entries)))
        listing = retry_network(catalog,monitor)
        source = dict(verified=True,provider='public_box',url=url,official_page=OFFICIAL,
                      expected_name=metadata['name'],size_bytes=metadata['size'],sha1=metadata['sha1'],
                      remote_identity=dict(size=metadata['size'],sha1=metadata['sha1'],version=metadata['file_version']['id']),
                      required_extra_bytes=listing['unpacked_bytes']+12*2**30)
        atomic_json_save(dict(source=source,catalog=listing),folder/'source.json')
        archive=folder/metadata['name']
        if archive.exists():
            sha=hashlib.sha1()
            with archive.open('rb') as stream:
                while block:=stream.read(2**20):
                    if monitor.stopping():
                        raise InterruptedError('Stop requested')
                    sha.update(block)
            if archive.stat().st_size!=metadata['size'] or sha.hexdigest()!=metadata['sha1']:
                raise ValueError('Existing Dev archive differs from official identity')
        else:
            retry_network(lambda: download(source,archive,monitor,config.get('reserve_gib',100)),monitor)
        if not archive.exists():
            raise InterruptedError('Download stopped')
        return archive
    with workflow_lease(root,'ingest','synthtab_dev'):
        if verify_only:
            return stage('verify',lambda m: verify_dev(folder/'SynthTab_Dev.zip',folder/'source',m,allow_missing=allow_missing))
        archive=stage('download',get_archive)
        destination=folder/'source'
        stage('extract',lambda m: extract(archive,destination,m,config.get('reserve_gib',100)))
        report=stage('verify',lambda m: verify_dev(archive,destination,m,allow_missing=allow_missing))
        aliases=stage('dev_audit',lambda m: aliases_and_overlap(report,config,m))
        output=folder/'prepared'
        manifest=stage('prepare',lambda m: prepare(monitors/'verify'/'synthtab_dev'/'verification.json',output,m,aliases,config.get('reserve_gib',100)))
        if not manifest['complete']:
            raise InterruptedError('Preparation stopped')
        stage('dev_statistics',lambda m: statistics(manifest,report,folder,m))
        finalize_dev(config)


def finalize_dev(config):
        """Write an inactive proposed config and an explicitly provisional budget."""
        root=Path(config['root'])
        folder=root/'dev'
        manifest=json.loads((folder/'prepared'/'manifest.json').read_text(encoding='utf-8'))
        if not manifest.get('complete'):
            raise ValueError('Completed Dev preparation required')
        statistics_payload=json.loads((folder/'statistics.json').read_text(encoding='utf-8'))
        benchmark=json.loads((root/'benchmark_result.json').read_text(encoding='utf-8'))
        train_frames=statistics_payload['frames_by_split'].get('train',0)
        estimates={row['model']:5*train_frames/row['frames_per_second']
                   for row in benchmark['loaders']['packed'] if row['state']=='completed'}
        budget=dict(provisional_train_only_seconds_5_epochs_fp32_batch256=estimates,
                    disclaimer='Les Paul benchmark speed is not a Dev measurement; excludes Val, I/O initialization and checkpoint; do not promise wall time',
                    free_disk_bytes=require_space(folder,reserve_gib=config.get('reserve_gib',100)))
        atomic_json_save(budget,folder/'budget.json')
        proposed=dict(config)
        proposed.pop('group_aliases_review',None)
        proposed.pop('group_aliases_review_sha256',None)
        proposed['group_aliases']={}
        proposed['artifact_examples']=str(folder/'validation_examples.json')
        proposed['chunks']=[dict(id='synthtab_dev',enabled=True,
            archive=str(folder/'SynthTab_Dev.zip'),extraction_root=str(folder/'source'),
            verification=str(root/'monitors'/'verify'/'synthtab_dev'/'verification.json'),
            manifest=str(folder/'prepared'/'manifest.json'),accept_rejected_annotations=True)]
        atomic_json_save(proposed,folder/'training_config.proposed.json')
        report=folder/'DEV_REPORT.md'
        marker='\n## Предварительный бюджет\n'
        text=report.read_text(encoding='utf-8').split(marker)[0]
        text+=marker+'Это экстраполяция скорости Les Paul, не замер Dev: только Train,\nбез Val, checkpoint и инициализации. Не гарантированный срок.\n\n'
        text+='\n'.join(f'- {name}: 5 эпох, ориентир {seconds/3600:.2f} ч только Train.' for name,seconds in estimates.items())
        text+='\n\nНеактивный проект конфигурации: training_config.proposed.json.\nОсновные настройки не изменены, обучение не запускалось.\n'
        report.write_text(text,encoding='utf-8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='training_config.json')
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--allow-missing-annotations',action='store_true',help='Requires explicit user approval to exclude whole missing-JAMS tracks')
    parser.add_argument('--finalize-existing',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.finalize_existing:
        config=load_config(args.config)
        directory=Path(config['root'])/'monitors'/'dev_summary'/'synthtab_dev'
        directory.mkdir(parents=True,exist_ok=True)
        with stage_logs(directory),Monitor(directory,'dev_statistics',chunk='SynthTab Dev') as monitor:
            finalize_dev(config)
            monitor.update(completed=1,total=1,unit='stages',last_success=str(Path(config['root'])/'dev'/'DEV_REPORT.md'))
    else:
        run(load_config(args.config),verify_only=args.verify_only,allow_missing=args.allow_missing_annotations)
