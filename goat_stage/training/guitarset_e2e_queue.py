"""Independent monitored GuitarSet end-to-end queue using the established runner."""
import argparse
from pathlib import Path
import subprocess

from dev_architecture_train import keep_awake
from experiment_runner import stage_logs
from goat_stage.common import CONFIG, PROJECT, digest, pin, read
from process_monitor import Monitor, alive
from workflow_lock import waiting_workflow_lease
from . import e2e_queue
from .e2e_model import CORE, EPOCHS, SEEDS, WINDOW


class GuitarSetQueue(e2e_queue.Queue):
    def __init__(self, config, out, monitor):
        self.config, self.out, self.monitor = config, out, monitor
        self.manifest = out / 'sequence_cache/manifest.json'
        manifest = read(self.manifest)
        identity = manifest['identity']
        if (identity['dataset'], identity['fold']) != ('GuitarSet', 0):
            raise ValueError('Expected audited GuitarSet fold 00')
        for key in ('source', 'split'):
            if digest(identity[key]) != identity[key + '_sha256']:
                raise ValueError('Original GuitarSet registration changed')
        files = [Path(__file__).with_name(name + '.py') for name in
                 ('guitarset_e2e_queue', 'guitarset_e2e_worker', 'guitarset_e2e_data', 'guitarset_e2e_examples',
                  'e2e_queue', 'e2e_worker', 'e2e_model', 'core', 'engine', 'gpu_worker', 'probe_launcher',
                  'official_backend', 'view_backend', 'graph_backend', 'shared_status_reader', 'artifact_io')]
        files += [PROJECT / name for name in ('models.py', 'audio_utils.py', 'train_utils.py', 'workflow_lock.py',
                  'process_monitor.py', 'dev_architecture_train.py', 'experiment_runner.py')]
        self.hashes = {str(path): digest(path) for path in files}
        self.registration = out / 'registration.json'
        manifest_sha = digest(self.manifest)
        pin(self.registration, dict(dataset='GuitarSet', fold=0, train_performers=['02', '03', '04', '05'],
            val_performer='01', test_performer='00', code=self.hashes, data=identity, manifest_sha256=manifest_sha,
            epochs=EPOCHS, seeds=list(SEEDS), window=WINDOW, core=CORE, lr=.0003, wd=0, dtype='float32',
            backend='official_reference_graphs', wsl=config['wsl_distro'], admission_hours=66, budget_hours=72,
            batch_candidates=[16, 8, 4], selection='macro_recording_validation_tab_f1',
            driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()))
        self.ledger = out / 'gpu_budget_72h.json'
        if not self.ledger.exists():
            pin(self.ledger, dict(active=False, used_seconds=0., limit_seconds=72 * 3600))
        self.request = dict(manifest=str(self.manifest), manifest_sha256=manifest_sha,
                            registration_sha256=digest(self.registration))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if not args.id.startswith('guitarset_e2e_') or not args.id.replace('_', '').isalnum():
        parser.error('Expected a guitarset_e2e_ experiment ID')
    config = read(CONFIG)
    root = Path(config['data_root'])
    out = root / 'guitarset' / args.id
    directory = root / 'monitors' / args.id
    status = directory / 'status.json'
    if status.exists():
        snapshot = read(status)
        if snapshot['state'] == 'running' and alive(snapshot['pid']):
            raise RuntimeError('GuitarSet experiment already running')
    e2e_queue.MODULE = 'goat_stage.training.guitarset_e2e_worker'
    with Monitor(directory, 'guitarset_end_to_end', gpu_limit_hours=72) as monitor, stage_logs(directory):
        with waiting_workflow_lease(config['data_root'], args.id, monitor), keep_awake():
            GuitarSetQueue(config, out, monitor).run()


if __name__ == '__main__':
    main()
