"""Inspect an official archive directory and disk budget without downloading it."""
import argparse
import math
from pathlib import Path
import shutil
import zipfile

from audio_utils import atomic_json_save, file_identity
from box_source import RemoteZipReader, resolve_public_box
from experiment_runner import load_config, stage_logs
from process_monitor import Monitor, read_json_snapshot


def inspect(config, chunk, monitor, *, verified_budget=False):
    source = chunk['source']
    monitor.update(total=3, unit='stages', current_file=source['official_page'])
    metadata, url, _ = resolve_public_box(source['official_page'])
    if metadata.get('name') != source['expected_name']:
        raise ValueError('Official archive name differs from the planned file')
    monitor.update(completed=1, last_success='Official file metadata')
    with zipfile.ZipFile(RemoteZipReader(url, metadata['size'])) as archive:
        entries = archive.infolist()
    unpacked = sum(e.file_size for e in entries)
    monitor.update(completed=2, last_success='Remote ZIP directory')
    pending_features = 0
    for candidate in config['chunks']:
        if not candidate['enabled']:
            continue
        report = read_json_snapshot(candidate['verification'])
        manifest = Path(candidate['manifest'])
        done = {r['audio_path'] for r in read_json_snapshot(manifest)['records']} if manifest.exists() else set()
        pending_features += sum(t['frames'] * (256 * 4 + 6 * 8)
                                for t in report['tracks'] if t['audio']['path'] not in done)
    acoustic_chunk = next(c for c in config['chunks'] if c['id'] == 'luthier_pick_part1')
    acoustic = acoustic_chunk['source']
    # Keep conservative budgets until audio durations are verified. Do not
    # mistake these budgets for measured cache sizes or available capacity.
    acoustic_budget = acoustic['unpacked_bytes'] + acoustic['feature_cache_budget_bytes'] + acoustic['temp_budget_bytes']
    acoustic_frames = None
    if verified_budget:
        report = read_json_snapshot(acoustic_chunk['verification'])
        if not report.get('complete') or file_identity(report['archive']['path']) != report['archive']:
            raise ValueError('Completed unchanged acoustic verification required')
        acoustic_frames = sum(t['frames'] for t in report['tracks'])
        # Extraction is already complete. Add 5% tensor metadata/filesystem
        # overhead to the exact float32 features and int64 label payload.
        acoustic_budget = math.ceil(acoustic_frames * 1072 * 1.05) + acoustic['temp_budget_bytes']
    new_cache_budget = 150 * 2**30
    required = pending_features + acoustic_budget + metadata['size'] + unpacked + new_cache_budget + 8 * 2**30
    free = shutil.disk_usage(config['root']).free
    reserve = config['reserve_gib'] * 2**30
    result = dict(complete=True, official_page=source['official_page'], name=metadata['name'],
                  size_bytes=metadata['size'], sha1=metadata.get('sha1'), download_url=url,
                  unpacked_bytes=unpacked, entries=len(entries),
                  flac_files=sum(e.filename.lower().endswith('.flac') for e in entries),
                  pending_preparation_bytes=pending_features, free_bytes=free,
                  acoustic_frames=acoustic_frames, acoustic_remaining_budget_bytes=acoustic_budget,
                  required_budget_bytes=required, reserve_bytes=reserve,
                  fits_conservative_budget=free >= required + reserve,
                  note=('Acoustic payload from verified frame counts plus 5% overhead; already extracted. Next cache still conservatively budgeted at 150 GiB.' if verified_budget else
                        'No full download. Both new caches budgeted at 150 GiB; acoustic extraction budget counted in full conservatively. Recalculate from verified durations.'))
    atomic_json_save(result, Path(config['root']) / 'sources' / chunk['id'] / ('verified_budget.json' if verified_budget else 'catalog.json'))
    monitor.update(completed=3, last_success='Disk budget recorded')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='training_config.json')
    parser.add_argument('--chunk', required=True)
    parser.add_argument('--verified-budget', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    chunk = next(c for c in config['chunks'] if c['id'] == args.chunk)
    kind = 'source_budget' if args.verified_budget else 'source_catalog'
    directory = Path(config['root']) / 'monitors' / kind / args.chunk
    directory.mkdir(parents=True, exist_ok=True)
    with stage_logs(directory):
        with Monitor(directory, kind, chunk=args.chunk) as monitor:
            print(inspect(config, chunk, monitor, verified_budget=args.verified_budget))
