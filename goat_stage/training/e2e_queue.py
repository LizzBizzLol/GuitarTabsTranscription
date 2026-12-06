"""Windows owner of the independent GOAT end-to-end experiment and GPU ledger."""
import argparse
from datetime import datetime
import math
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
from .e2e_model import CORE, EPOCHS, NAMES, SEEDS, WINDOW
from .probe_launcher import linux_path, measured_budget
from .shared_status_reader import read_json_shared

MODULE = 'goat_stage.training.e2e_worker'
VARIANTS = tuple((name, kind) for name in NAMES for kind in ('pointwise', 'mamba'))


class Queue:
    def __init__(self, config, out, monitor):
        self.config, self.out, self.monitor = config, out, monitor
        root = Path(config['data_root'])
        source = root / 'goat' / config['experiment_id']
        seal = source / 'data_admission_masked_v5.json'
        self.manifest = source / 'mel_cache_v1/manifest.json'
        manifest_sha = digest(self.manifest)
        if not read(seal)['data_admitted'] or read(seal)['manifest_sha256'] != manifest_sha:
            raise ValueError('Original masked GOAT seal does not match the manifest')
        files = [Path(__file__).with_name(name + '.py') for name in
                 ('e2e_model', 'e2e_worker', 'e2e_examples', 'e2e_queue', 'core', 'engine', 'gpu_worker',
                  'probe_launcher', 'official_backend', 'view_backend', 'graph_backend',
                  'shared_status_reader', 'artifact_io')]
        files += [PROJECT / name for name in ('models.py', 'audio_utils.py', 'train_utils.py', 'workflow_lock.py',
                  'process_monitor.py', 'dev_architecture_train.py', 'experiment_runner.py')]
        self.hashes = {str(path): digest(path) for path in files}
        self.registration = out / 'registration.json'
        pin(self.registration, dict(code=self.hashes, data_seal_sha256=digest(seal),
            manifest_sha256=manifest_sha, epochs=EPOCHS, seeds=list(SEEDS), window=WINDOW, core=CORE,
            lr=.0003, wd=0, dtype='float32', backend='official_reference_graphs',
            wsl=config['wsl_distro'], admission_hours=66, budget_hours=72, batch_candidates=[16, 8, 4],
            driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()))
        self.ledger = out / 'gpu_budget_72h.json'
        if not self.ledger.exists():
            pin(self.ledger, dict(active=False, used_seconds=0., limit_seconds=72 * 3600))
        self.request = dict(manifest=str(self.manifest), manifest_sha256=manifest_sha,
                            registration_sha256=digest(self.registration))

    def task(self, folder, **fields):
        resource_check(self.monitor, self.out, self.config)
        for path, sha in self.hashes.items():
            if digest(path) != sha:
                raise ValueError('Pinned code changed: ' + path)
        folder.mkdir(parents=True, exist_ok=True)
        pin(folder / 'request.json', dict(self.request, **fields))
        report = folder / 'report.json'
        if report.exists():
            result = read(report)
            if not result.get('complete') and not (fields['mode'] == 'pilot' and result.get('oom')):
                raise ValueError('Unfinished task needs audit: ' + str(folder))
            return result
        if (folder / 'stop.request').exists():
            raise InterruptedError('Worker stop is pending: ' + str(folder))
        prefix = ['wsl', '-d', self.config['wsl_distro']]
        command = prefix + ['--cd', linux_path(PROJECT), '--exec', '/opt/goat/bin/python',
                            '-u', '-m', MODULE, '--output', linux_path(folder)]
        self.monitor.event('task_started', task=str(folder))
        self.monitor.update(model=f"{fields['model']} · {fields['kind']} · seed {fields['seed']}",
                            phase='Opening registered worker', completed=0, total=0,
                            epoch=None, batch=None, validation=None, last_checkpoint_at=None)
        with measured_budget(self.ledger, str(folder.relative_to(self.out))) as (ledger, errors):
            with (folder / 'worker.stdout.log').open('ab') as stdout, (folder / 'worker.stderr.log').open('ab') as stderr:
                child = subprocess.Popen(command, stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
                reason = None
                try:
                    while child.poll() is None:
                        try:
                            if errors:
                                raise errors[0]
                            if ledger['used_seconds'] >= ledger['limit_seconds']:
                                raise InterruptedError('72 active GPU-hour limit reached')
                            resource_check(self.monitor, self.out, self.config)
                            progress = folder / 'progress.json'
                            status = read_json_shared(progress) if progress.exists() else {}
                            worker_beat = status.pop('heartbeat', None)
                            hours = ledger['used_seconds'] / 3600
                            phase = status.pop('phase', 'Opening registered worker')
                            self.monitor.update(phase=f'{phase} · GPU {hours:.2f}/72 h', gpu_hours_used=hours,
                                                worker_pid=child.pid, worker_heartbeat=worker_beat, **status)
                        except Exception as exc:
                            reason = exc
                            (folder / 'stop.request').touch()
                            break
                        time.sleep(.5)
                    if reason is not None:
                        raise reason
                    if child.returncode:
                        raise RuntimeError('WSL worker failed. See ' + str(folder / 'worker.stderr.log'))
                finally:
                    if child.poll() is None:
                        (folder / 'stop.request').touch()
                        try:
                            child.wait(timeout=120)
                        except subprocess.TimeoutExpired:
                            ledger['unreconciled_worker'] = True
                            raise RuntimeError('Worker did not acknowledge stop; budget requires reconciliation')
        self.monitor.event('task_finished', task=str(folder))
        return read(report)

    def admission(self):
        path = self.out / 'admission.json'
        if path.exists():
            receipt = read(path)
            if receipt['registration_sha256'] != self.request['registration_sha256']:
                raise ValueError('Admission belongs to another registration')
            for row in receipt['pilots']:
                if digest(row['path']) != row['sha256']:
                    raise ValueError('Pilot receipt changed')
            return receipt
        pilot_receipts = []
        for size in (16, 8, 4):
            results = []
            for name, kind in VARIANTS:
                out = self.out / 'pilots' / f'{size}_{name}_{kind}'
                result = self.task(out, mode='pilot', model=name, kind=kind, seed=42, batch_size=size)
                path_to_report = out / 'report.json'
                pilot_receipts.append(dict(path=str(path_to_report), sha256=digest(path_to_report)))
                if result.get('oom'):
                    break
                if not result['complete'] or not result['exact_cuda_resume']:
                    raise ValueError('Pilot did not certify exact resume')
                results.append(result)
            if len(results) == len(VARIANTS):
                break
        used = read(self.ledger)['used_seconds']
        possible = len(results) == len(VARIANTS)
        forecast = (used + 1.3 * len(SEEDS) * sum(row['fit_seconds'] + row['evaluation_seconds']
                                                 for row in results)) if possible else None
        receipt = dict(admitted=possible and forecast <= 66 * 3600,
                       batch_size=size if possible else None, forecast_seconds=forecast,
                       pilot_seconds=used, pilots=pilot_receipts, results=results,
                       registration_sha256=self.request['registration_sha256'])
        pin(path, receipt)
        return receipt

    def run(self):
        admission = self.admission()
        if not admission['admitted']:
            self.monitor.update(phase='Admission denied', admission=admission)
            raise InterruptedError('Production queue not admitted by six-variant resource forecast')
        size = admission['batch_size']
        fits = {}
        for name, kind in VARIANTS:
            for seed in SEEDS:
                key = f'{name}_{kind}_{seed}'
                out = self.out / 'fits' / key
                result = self.task(out, mode='fit', model=name, kind=kind, seed=seed, batch_size=size)
                report = out / 'report.json'
                best = out / 'best_checkpoint.pt'
                for ckpt in ('last_checkpoint', 'best_checkpoint'):
                    if digest(out / (ckpt + '.pt')) != result['checkpoints'][ckpt]['sha256']:
                        raise ValueError('Completed checkpoint changed')
                fits[key] = dict(model=name, kind=kind, seed=seed, best_path=str(best),
                                 best_sha256=digest(best), report=str(report), report_sha256=digest(report),
                                 backbone_initial_sha256=read(out / 'initialization.json')['backbone_sha256'])
        for name in NAMES:
            for seed in SEEDS:
                if fits[f'{name}_pointwise_{seed}']['backbone_initial_sha256'] != fits[f'{name}_mamba_{seed}']['backbone_initial_sha256']:
                    raise ValueError('Pair initialization mismatch; Test remains closed')
        registry = self.out / 'final_registry.json'
        pin(registry, dict(fits=fits, registration_sha256=self.request['registration_sha256'],
                           admission_sha256=digest(self.out / 'admission.json')))
        evaluations = {}
        for key, fit in fits.items():
            out = self.out / 'evaluation' / key
            result = self.task(out, mode='evaluate', model=fit['model'], kind=fit['kind'], seed=fit['seed'],
                               batch_size=size, registry=str(registry), registry_sha256=digest(registry), fit_id=key)
            if not result['complete'] or result['registry_sha256'] != digest(registry):
                raise ValueError('Wrong evaluation receipt')
            report = out / 'report.json'
            evaluations[key] = dict(path=str(report), sha256=digest(report))
        pin(self.out / 'compute_complete.json', dict(evaluations=evaluations, registry_sha256=digest(registry),
            used_seconds=read(self.ledger)['used_seconds']))
        self.monitor.update(phase='Compute complete · report pending', completed=18, total=18, unit='fits')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if not args.id.startswith('goat_e2e_') or not args.id.replace('_', '').isalnum():
        parser.error('Expected a separate goat_e2e_ experiment id')
    config = read(CONFIG)
    root = Path(config['data_root'])
    out = root / 'goat' / args.id
    directory = root / 'monitors' / args.id
    status = directory / 'status.json'
    if status.exists():
        old = read(status)
        if old['state'] == 'running' and alive(old['pid']):
            raise RuntimeError('Experiment already running')
    out.mkdir(exist_ok=True)
    with Monitor(directory, 'goat_end_to_end', gpu_limit_hours=72) as monitor, stage_logs(directory):
        with waiting_workflow_lease(config['data_root'], args.id, monitor), keep_awake():
            Queue(config, out, monitor).run()


if __name__ == '__main__':
    main()

