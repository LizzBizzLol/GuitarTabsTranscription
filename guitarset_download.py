"""Official GuitarSet mic/annotation downloads only; no extraction or training."""
import argparse
import hashlib
from pathlib import Path
import json
import urllib.request
import zipfile

from audio_utils import atomic_json_save
from experiment_runner import load_config, stage_logs
from process_monitor import Monitor, require_space
from synthtab_tools import download
from workflow_lock import workflow_lease

API = 'https://zenodo.org/api/records/3371780'
OFFICIAL = 'https://zenodo.org/records/3371780'
FILES = ('annotation.zip', 'audio_mono-mic.zip')


def verify_archive(path, item, monitor):
    digest = hashlib.md5()
    done = 0
    monitor.update(total=item['size'], completed=0, unit='bytes', phase='md5', current_file=str(path))
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            if monitor.stopping():
                raise InterruptedError('GuitarSet verification stopped')
            digest.update(block)
            done += len(block)
            monitor.update(completed=done)
    if done != item['size'] or 'md5:' + digest.hexdigest() != item['checksum']:
        raise ValueError(f'Official size/checksum mismatch: {path}')
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        total, done = sum(e.file_size for e in entries), 0
        monitor.update(total=total, completed=0, unit='bytes', phase='crc')
        for entry in entries:
            if monitor.stopping():
                raise InterruptedError('GuitarSet CRC stopped')
            monitor.update(current_file=entry.filename)
            with archive.open(entry) as stream:
                for block in iter(lambda: stream.read(2**20), b''):
                    if monitor.stopping():
                        raise InterruptedError('GuitarSet CRC stopped')
                    done += len(block)
                    monitor.update(completed=done)
    return dict(file=str(path), checksum=item['checksum'], archive_bytes=item['size'],
                entries=len(entries), unpacked_bytes=total, md5_verified=True, crc_verified=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(config['root'])
    folder = root / 'guitarset'
    directory = root / 'monitors' / 'guitarset_download' / 'all'
    with workflow_lease(root, 'download', 'guitarset'):
        with Monitor(directory, 'guitarset_download', chunk='GuitarSet mono-mic + JAMS') as parent, stage_logs(directory):
            parent.update(total=0, phase='Confirm official metadata')
            with urllib.request.urlopen(API, timeout=30) as response:
                metadata = json.load(response)
            items = {f['key']: f for f in metadata['files']}
            chosen = [items[name] for name in FILES]
            require_space(root, needed=sum(f['size'] for f in chosen) + 4 * 2**30,
                          reserve_gib=config.get('reserve_gib', 100))
            folder.mkdir(parents=True, exist_ok=True)
            atomic_json_save(dict(record=OFFICIAL, files=chosen, license=metadata['metadata'].get('license'),
                                  extraction_cache_estimate_bytes=4 * 2**30), folder / 'source.json')
            results = []
            for index, item in enumerate(chosen):
                if parent.stopping():
                    raise InterruptedError('GuitarSet download stopped')
                parent.update(total=2, completed=index, unit='stages', phase=item['key'], last_success=item['key'])
                local = directory / item['key'].replace('.', '_')
                with Monitor(local, 'download', chunk='GuitarSet', phase='download') as child, stage_logs(local):
                    stop = child.stopping
                    child.stopping = lambda: parent.stopping() or stop()
                    path = folder / item['key']
                    if not path.exists():
                        source = dict(verified=True, official_page=OFFICIAL, size_bytes=item['size'],
                                      required_extra_bytes=4 * 2**30, url=item['links']['self'])
                        download(source, path, child, config.get('reserve_gib', 100))
                    if not path.exists() or child.stopping():
                        raise InterruptedError('GuitarSet download stopped; partial retained')
                    results.append(verify_archive(path, item, child))
                    atomic_json_save(dict(complete=False, files=results), folder / 'download_result.json')
                parent.update(completed=index + 1)
            atomic_json_save(dict(complete=True, files=results, extracted=False, trained=False), folder / 'download_result.json')
            from dev_training import project_event
            project_event('GuitarSet mono-mic and annotations downloaded; official MD5 and ZIP CRC passed. Not extracted or trained.')


if __name__ == '__main__':
    main()
