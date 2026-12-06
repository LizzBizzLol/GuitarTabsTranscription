"""Short CPU-only Windows reader / WSL atomic writer integration probe."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from .shared_status_reader import read_json_shared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--writer', action='store_true')
    args = parser.parse_args()
    path = Path('/mnt/d/DATA/GuitarTabsTranscription/goat/goat_mamba_20261021/supervision_io_probe/progress.json'
        if args.writer else 'D:/DATA/GuitarTabsTranscription/goat/goat_mamba_20261021/supervision_io_probe/progress.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.writer:
        from .artifact_io import atomic_json_save
        for i in range(1000):
            atomic_json_save(dict(step=i), path)
            time.sleep(.002)
        return
    started = time.monotonic()
    child = subprocess.Popen(['wsl', '-d', 'GOAT-Ubuntu-24.04', '--cd', '/mnt/d/GuitarTabsTranscription',
        '--exec', '/opt/goat/bin/python', '-m', 'goat_stage.training.supervision_io_probe', '--writer'])
    count = 0
    while child.poll() is None:
        if path.exists():
            value = read_json_shared(path)
            assert 0 <= value['step'] < 1000
            count += 1
        time.sleep(.001)
    if child.returncode:
        raise RuntimeError('WSL writer failed')
    assert read_json_shared(path)['step'] == 999
    result = dict(wsl_writes=1000, windows_reads=count, final_step=999,
                  seconds=time.monotonic()-started, complete=True)
    from audio_utils import atomic_json_save
    atomic_json_save(result, path.with_name('report.json'))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
