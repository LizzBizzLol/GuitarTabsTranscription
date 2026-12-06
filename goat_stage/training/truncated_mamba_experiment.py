"""Monitor and meter the separate GuitarSet post-pooling Mamba experiment."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time

from audio_utils import atomic_json_save
from dev_architecture_train import keep_awake
from experiment_runner import stage_logs
from goat_stage.common import CONFIG, PROJECT, digest, pin, read, resource_check
from process_monitor import Monitor, alive
from workflow_lock import waiting_workflow_lease
from .probe_launcher import awake_seconds, linux_path
from .shared_status_reader import read_json_shared

ID = 'truncated_mamba_20261129'
NAME = 'TruncatedFrequencyUNet'
KINDS = ('pointwise', 'mamba', 'combined')
SEEDS = (42, 43, 44)
BATCHES = (16, 8, 4, 2, 1)
CAP = 24 * 3600
ADMISSION = 22 * 3600


def project_log(message):
    stamp = datetime.now().astimezone().isoformat(timespec='seconds')
    with (PROJECT/'PROJECT_LOG.md').open('a', encoding='utf-8') as stream:
        stream.write(f'\n- {stamp}: {ID}. {message}\n')


class Experiment:
    def __init__(self, root, out, config, monitor):
        self.out, self.config, self.monitor = out, config, monitor
        self.manifest = root/'guitarset/guitarset_followup_20261110/manifests/fold01.json'
        prior_reg = read(self.manifest.parent.parent/'registration.json')
        self.manifest_sha = digest(self.manifest)
        if self.manifest_sha != prior_reg['manifests']['1'][str(self.manifest)]:
            raise ValueError('Original fold 01 manifest SHA changed')
        self.audit_split(root)
        names = ('truncated_mamba_experiment', 'truncated_mamba_worker', 'truncated_unet_mamba',
                 'followup_worker', 'followup_model', 'guitarset_e2e_examples', 'e2e_worker',
                 'e2e_model', 'engine', 'gpu_worker', 'artifact_io', 'core',
                 'graph_backend', 'view_backend', 'official_backend', 'probe_launcher',
                 'shared_status_reader')
        paths = [Path(__file__).with_name(name+'.py') for name in names]
        paths.extend(PROJECT/name for name in ('models.py', 'audio_utils.py', 'train_utils.py',
                     'workflow_lock.py', 'goat_stage/common.py', 'process_monitor.py', 'goat_stage/config.json'))
        self.code = {str(path): digest(path) for path in paths}
        self.registration = out/'registration.json'
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                       '--format=csv,noheader'], text=True).strip()
        self.env = dict(torch='2.5.1+cu121', mamba_ssm='2.2.4', gpu_and_driver=gpu, wsl=config['wsl_distro'])
        pin(self.registration, dict(id=ID, code=self.code, manifest=str(self.manifest),
            manifest_sha256=self.manifest_sha, fold=1, env=self.env,
            training=dict(epochs=5, dtype='float32', optimizer='AdamW', lr=.0003, wd=0,
                          window=33, core=17, seeds=list(SEEDS), batch_candidates=list(BATCHES),
                          kinds=list(KINDS), fixed_bn_running_stats=True,
                          best='max validation macro Tab F1, earliest on tie'),
            resource=dict(hard_limit_hours=24, admission_hours=22, forecast_multiplier=1.3,
                          ram_limit_gib=config['ram_limit_gib'], mmap_limit_gib=config['mmap_limit_gib'],
                          disk_reserve_gib=config['reserve_gib'])))
        self.reg_sha = digest(self.registration)
        self.ledger_path = out/'gpu_budget_24h.json'
        if not self.ledger_path.exists():
            pin(self.ledger_path, dict(active=False, used_seconds=0., limit_seconds=CAP))
        self.ledger = read(self.ledger_path)
        if self.ledger['active'] or self.ledger['limit_seconds'] != CAP or not (0 <= self.ledger['used_seconds'] <= CAP):
            raise ValueError('Unreconciled or invalid budget ledger')

    def audit_split(self, root):
        manifest = read(self.manifest)
        protocol = read(root/'weekly/real_audio_20261018/performer_protocol.json')
        fold = next(row for row in protocol['folds'] if row['fold'] == 1)
        if (manifest['fold'] != 1 or fold['val_performer'] != manifest['val_performer']
                or fold['test_performer'] != manifest['test_performer']
                or len(fold['composition_overlap']) != 30
                or fold['composition_overlap'] != manifest['composition_overlap']):
            raise ValueError('Unexpected fold design')
        duplicates = {}
        for role in ('train', 'val', 'test'):
            rows = [r for r in manifest['records'] if r['split'] == role]
            ids = fold['parts'][role]
            if [r['audio'] for r in rows] != [protocol['record_ids'][i] for i in ids]:
                raise ValueError('Split order or coverage changed')
            expected = {'train': {'00','03','04','05'}, 'val': {'02'}, 'test': {'01'}}[role]
            if {str(r['performer']).zfill(2) for r in rows} != expected:
                raise ValueError('Performer role changed')
            for idx in ids:
                if duplicates.setdefault(protocol['duplicate_ids'][idx], role) != role:
                    raise ValueError('Duplicate crossed the split')

    def task(self, folder, mode, kind, seed, size, **extra):
        resource_check(self.monitor, self.out, self.config)
        if digest(self.registration) != self.reg_sha or digest(self.manifest) != self.manifest_sha:
            raise ValueError('Registered experiment inputs changed')
        for path, sha in self.code.items():
            if digest(path) != sha:
                raise ValueError('Registered code changed: ' + path)
        folder.mkdir(parents=True, exist_ok=True)
        pin(folder/'request.json', dict(model=NAME, kind=kind, seed=seed, batch_size=size,
            mode=mode, fold=1, registration=str(self.registration), registration_sha256=self.reg_sha,
            manifest=str(self.manifest), manifest_sha256=self.manifest_sha, **extra))
        report = folder/'report.json'
        if report.exists():
            result = read(report)
            if not result['complete']:
                raise ValueError('Incomplete receipt: ' + str(report))
            return result
        if (folder/'stop.request').exists():
            raise InterruptedError('Worker stop flag requires audit: ' + str(folder))
        if self.ledger['used_seconds'] >= CAP-120:
            raise InterruptedError('GPU reserve for committing a checkpoint reached')
        label = f'GuitarSet 01 | {kind} | seed {seed} | B={size}'
        self.monitor.update(model=label, phase=f'{mode}: verifying inputs', completed=0, total=0,
                            epoch=None, batch=None, global_step=None, last_checkpoint_at=None,
                            gpu_hours_used=self.ledger['used_seconds']/3600, worker_heartbeat=None)
        self.monitor.event('task_started', mode=mode, task=str(folder))
        command = ['wsl.exe', '-d', self.config['wsl_distro'], '--cd', linux_path(PROJECT), '--exec',
                   '/opt/goat/bin/python', '-u', '-m', 'goat_stage.training.truncated_mamba_worker',
                   '--output', linux_path(folder)]
        self.ledger.update(active=True, stage=str(folder.relative_to(self.out)), pid=os.getpid(),
                           clock='Windows QueryUnbiasedInterruptTime')
        atomic_json_save(self.ledger, self.ledger_path)
        previous = awake_seconds()

        def charge():
            nonlocal previous
            now = awake_seconds()
            self.ledger['used_seconds'] += max(0., now - previous)
            previous = now
            atomic_json_save(self.ledger, self.ledger_path)

        child = None
        orphan = False
        try:
            with (folder/'worker.stdout.log').open('ab') as stdout, (folder/'worker.stderr.log').open('ab') as stderr:
                child = subprocess.Popen(command, stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
                while child.poll() is None:
                    charge()
                    if self.ledger['used_seconds'] >= CAP-120:
                        raise InterruptedError('GPU limit approaching; committing checkpoint')
                    resource_check(self.monitor, self.out, self.config)
                    progress = folder/'progress.json'
                    stats = read_json_shared(progress) if progress.exists() else {}
                    heartbeat = stats.pop('heartbeat', None)
                    stats.pop('model', None)
                    phase = stats.pop('phase', f'{mode}: verifying inputs')
                    hours = self.ledger['used_seconds']/3600
                    self.monitor.update(model=label, phase=f'{phase} | GPU {hours:.3f}/24 h',
                                        gpu_hours_used=hours, worker_pid=child.pid,
                                        worker_heartbeat=heartbeat, **stats)
                    time.sleep(.7)
                if child.returncode != 0:
                    raise RuntimeError('Worker failed; inspect ' + str(folder/'worker.stderr.log'))
        finally:
            if child is not None and child.poll() is None:
                (folder/'stop.request').touch()
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    orphan = True
            self.ledger['active'] = orphan
            charge()
            if orphan:
                raise RuntimeError('WSL worker still active; reconcile GPU ledger before restart')
        result = read(report)
        if not result['complete']:
            raise ValueError('Worker did not finish')
        self.monitor.event('task_finished', mode=mode, task=str(folder))
        return result

    def admit(self):
        attempts = []
        selected = None
        for size in BATCHES:
            receipts = {}
            for kind in KINDS:
                folder = self.out/'pilots'/f'batch{size:02d}'/kind
                result = self.task(folder, 'pilot', kind, 42, size)
                report = folder/'report.json'
                receipts[kind] = dict(path=str(report), sha256=digest(report), **result)
                if not result['available']:
                    break
                if not result['exact_cuda_resume']:
                    raise ValueError('Exact resume was not verified')
            attempts.append(dict(batch_size=size, receipts=receipts))
            if len(receipts) == len(KINDS) and all(r['available'] for r in receipts.values()):
                selected = size
                remaining = len(SEEDS) * sum(r['fit_seconds'] + r['evaluation_seconds'] for r in receipts.values())
                break
        used = self.ledger['used_seconds']
        forecast = used + 1.3*remaining if selected else None
        return dict(batch_size=selected, attempts=attempts, used_seconds=used, forecast_total_seconds=forecast,
                    estimated_remaining_seconds=remaining if selected else None,
                    admitted=forecast is not None and forecast <= ADMISSION,
                    registration_sha256=self.reg_sha)

    def run(self):
        path = self.out/'admission.json'
        if not path.exists():
            pin(path, self.admit())
            result = read(path)
            forecast = result['forecast_total_seconds']
            status = f'Прогноз с запасом {forecast/3600:.2f} GPU-ч при B={result["batch_size"]}.' if forecast is not None else 'Общий батч не помещается в VRAM.'
            project_log(status + (' Серия допущена.' if result['admitted'] else ' Серия не допущена.'))
        admission = read(path)
        if admission['registration_sha256'] != self.reg_sha:
            raise ValueError('Admission registration mismatch')
        if not admission['admitted']:
            self.monitor.update(phase='Admission declined | pilot report pending')
            return
        size = admission['batch_size']
        proof = dict(admission=str(path), admission_sha256=digest(path))
        fits = {}
        for seed in SEEDS:
            for kind in KINDS:
                key = f'{kind}_{seed}'
                folder = self.out/'fits'/key
                result = self.task(folder, 'fit', kind, seed, size, **proof)
                if len(result['history']) != 5 or result['trainable'] != result['parameters']:
                    raise ValueError('Fit history or trainable parameters do not match protocol')
                report, best, last = (folder/name for name in ('report.json', 'best_checkpoint.pt', 'last_checkpoint.pt'))
                for checkpoint in (best, last):
                    if digest(checkpoint) != result['checkpoints'][checkpoint.stem]['sha256']:
                        raise ValueError('Checkpoint digest mismatch')
                fits[key] = dict(kind=kind, seed=seed, report=str(report), report_sha256=digest(report),
                                 best=str(best), best_sha256=digest(best), last=str(last), last_sha256=digest(last),
                                 backbone_sha256=read(folder/'initialization.json')['backbone_sha256'])
        for seed in SEEDS:
            if len({fits[f'{kind}_{seed}']['backbone_sha256'] for kind in KINDS}) != 1:
                raise ValueError('Different initial backbone weights for the same seed')
        reg = self.out/'final_registry.json'
        pin(reg, dict(fold=1, fits=fits, registration_sha256=self.reg_sha, admission_sha256=proof['admission_sha256']))
        reg_sha = digest(reg)
        evaluations = {}
        for key, fit in fits.items():
            folder = self.out/'evaluation'/key
            result = self.task(folder, 'evaluate', fit['kind'], fit['seed'], size, registry=str(reg),
                               registry_sha256=reg_sha, fit_id=key, **proof)
            if result['registry_sha256'] != reg_sha:
                raise ValueError('Evaluation used a different registry')
            report = folder/'report.json'
            evaluations[key] = dict(path=str(report), sha256=digest(report))
        marker = self.out/'compute_complete.json'
        if not marker.exists():
            pin(marker, dict(evaluations=evaluations, registry_sha256=reg_sha, used_seconds=self.ledger['used_seconds']))
            project_log(f'Закреплены 9 пар last/best и завершены 9 оценок. Расход {self.ledger["used_seconds"]/3600:.2f} GPU-ч.')
        self.monitor.update(phase='Compute complete | report pending', completed=9, total=9, unit='fits')


def main():
    argparse.ArgumentParser().parse_args()
    config = read(CONFIG)
    root = Path(config['data_root'])
    out = root/'guitarset'/ID
    directory = root/'monitors'/ID
    status = directory/'status.json'
    if status.exists():
        state = read_json_shared(status)
        if state['state'] in ('running','waiting') and alive(state['pid']):
            raise RuntimeError('This experiment is already running')
    out.mkdir(exist_ok=True)
    with Monitor(directory, ID, gpu_limit_hours=24, fold=1) as monitor, stage_logs(directory):
        with waiting_workflow_lease(root, ID, monitor), keep_awake():
            Experiment(root, out, config, monitor).run()


if __name__ == '__main__':
    main()
