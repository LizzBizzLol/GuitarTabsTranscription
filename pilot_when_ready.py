"""Run only the GPU pilot after the current data stages finish successfully."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from experiment_runner import load_config, stage_logs
from process_monitor import Monitor, read_json_snapshot, statuses


DEPENDENCIES = (('prepare', 'peregrine_clean_neck'), ('ingest', 'luthier_pick_part1'))


def readiness(root):
    done = 0
    snapshots = statuses(root / 'monitors')
    by_directory = {Path(s['directory']): s for s in snapshots}
    for task, chunk in DEPENDENCIES:
        path = root / 'monitors' / task / chunk / 'status.json'
        if not path.exists():
            continue
        state = by_directory.get(path.parent, read_json_snapshot(path))
        if state['state'] in ('error', 'stopped'):
            raise ValueError(f"Dependency {task}/{chunk} did not succeed: {state.get('error')}")
        done += state['state'] == 'completed'
    active = any(s['kind'] in ('download', 'extract', 'verify', 'prepare', 'ingest')
                 and s['state'] in ('running', 'waiting') for s in snapshots)
    return done, done == len(DEPENDENCIES) and not active


def run(config_path, monitor):
    config = load_config(config_path)
    root = Path(config['root'])
    while True:
        if monitor.stopping():
            raise InterruptedError('Waiting pilot stopped')
        done, ready = readiness(root)
        monitor.update(state='waiting', completed=done, total=len(DEPENDENCIES), unit='stages',
                       current_file='Waiting for data preparation and acoustic integrity check')
        if ready:
            break
        time.sleep(5)
    config = load_config(config_path)
    for chunk in config['chunks']:
        if chunk['enabled'] and not read_json_snapshot(chunk['manifest']).get('complete'):
            raise ValueError(f"Incomplete manifest before pilot: {chunk['id']}")
    monitor.update(state='running', completed=0, total=1, current_file='GPU pilot: four models')
    with (monitor.directory / 'child.stdout.log').open('a', encoding='utf-8') as out, \
         (monitor.directory / 'child.stderr.log').open('a', encoding='utf-8') as err:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).with_name('experiment_runner.py')),
                                  'pilot', '--config', str(Path(config_path).resolve())], stdout=out, stderr=err)
        monitor.event('pilot_started', pid=child.pid)
        while child.poll() is None:
            if monitor.stopping():
                # Child models have their own stop flags. Request a saved-step
                # stop, never kill an optimizer or checkpoint write in flight.
                pilot_root = root / 'monitors' / 'pilot'
                pilot_root.mkdir(parents=True, exist_ok=True)
                for state in statuses(pilot_root):
                    if state['state'] == 'running':
                        (Path(state['directory']) / 'stop.request').touch()
            time.sleep(2)
        if monitor.stopping():
            raise InterruptedError('Pilot stopped with checkpoint preservation')
        if child.returncode:
            raise RuntimeError(f"Pilot failed (exit {child.returncode}); see pilot logs")
    monitor.update(completed=1, last_success='Pilot complete; main training not started')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='training_config.json')
    args = parser.parse_args()
    root = Path(load_config(args.config)['root'])
    directory = root / 'monitors' / 'pilot_wait' / 'all'
    directory.mkdir(parents=True, exist_ok=True)
    with stage_logs(directory):
        with Monitor(directory, 'pilot_wait') as monitor:
            run(args.config, monitor)
