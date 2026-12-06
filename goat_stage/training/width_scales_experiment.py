"""Windows supervisor for the five-fold GuitarSet Mamba width and scale study."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import statistics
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
from .width_scales_protocol import (
    ADMISSION, BATCHES, CAP, CORE, EPOCHS, FITS, FOLDS, ID, MARGIN, ROLES, SCALES, SEEDS,
    WIDTHS, WINDOW, batch_counts, estimate, fit_key,
)


def journal(message):
    stamp = datetime.now().astimezone().isoformat(timespec='seconds')
    with (PROJECT/'PROJECT_LOG.md').open('a', encoding='utf-8') as stream:
        stream.write(f'\n- {stamp}: {ID}. {message}\n')


class Study:
    def __init__(self, root, output, config, monitor):
        self.out, self.config, self.monitor = output, config, monitor
        self.manifests, self.rows = self.verify_folds(root)
        self.registration = output/'registration.json'
        modules = ('width_scales_experiment', 'width_scales_protocol', 'width_scales_model',
                   'width_scales_worker', 'truncated_unet_mamba', 'e2e_worker', 'followup_worker',
                   'followup_model', 'e2e_model', 'engine', 'core', 'gpu_worker', 'artifact_io',
                   'guitarset_e2e_examples', 'view_backend', 'official_backend', 'graph_backend',
                   'probe_launcher', 'shared_status_reader')
        files = [Path(__file__).with_name(module+'.py') for module in modules]
        files += [PROJECT/file for file in ('models.py', 'audio_utils.py', 'train_utils.py',
                  'workflow_lock.py', 'experiment_runner.py', 'process_monitor.py',
                  'dev_architecture_train.py', 'goat_stage/common.py', 'goat_stage/config.json')]
        self.code = {str(path): digest(path) for path in files}
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                       '--format=csv,noheader'], text=True).strip()
        pin(self.registration, dict(id=ID, manifests=self.manifests, code=self.code,
            env=dict(torch='2.5.1+cu121', mamba_ssm='2.2.4', wsl=config['wsl_distro'], gpu_driver=gpu),
            training=dict(window=WINDOW, core=CORE, epochs=EPOCHS, seeds=list(SEEDS), dtype='float32',
                          lr=.0003, wd=0, optimizer='AdamW', bn_running_stats='fixed',
                          best='max Validation Tab F1, earliest on tie'),
            architecture=dict(widths=list(WIDTHS), scales=list(SCALES), backend='official_reference_unbind',
                              full_residual=True, d_state=16, d_conv=4, expand=2, blocks_per_direction=1),
            fits=[fit_key(*item) for item in FITS], batches=list(BATCHES),
            budget=dict(hard_seconds=CAP, admission_seconds=ADMISSION, margin=MARGIN,
                        min_disk_gib=config['reserve_gib'], ram_gib=config['ram_limit_gib'],
                        mmap_gib=config['mmap_limit_gib'], clock='Windows QueryUnbiasedInterruptTime')))
        self.reg_sha = digest(self.registration)
        self.ledger_path = output/'gpu_budget_36h.json'
        if not self.ledger_path.exists():
            pin(self.ledger_path, dict(active=False, used_seconds=0., limit_seconds=CAP))
        self.ledger = read(self.ledger_path)
        if self.ledger['active'] or self.ledger['limit_seconds'] != CAP or not 0 <= self.ledger['used_seconds'] <= CAP:
            raise ValueError('GPU ledger requires reconciliation')
        self.fit_count = self.eval_count = 0

    @staticmethod
    def verify_folds(root):
        prior = root/'guitarset/guitarset_followup_20261110'
        protocol_path = root/'weekly/real_audio_20261018/performer_protocol.json'
        registered = read(prior/'registration.json')
        if digest(protocol_path) != registered['source_sha256'][str(protocol_path)]:
            raise ValueError('Performer protocol checksum changed')
        protocol = read(protocol_path)
        manifests, rows = {}, {}
        for fold in FOLDS:
            path = prior/'manifests'/f'fold{fold:02d}.json'
            sha = digest(path)
            if sha != registered['manifests'][str(fold)][str(path)]:
                raise ValueError('Original fold manifest checksum changed: ' + str(path))
            sealed = read(path)
            reference = next(entry for entry in protocol['folds'] if entry['fold'] == fold)
            if (sealed['fold'] != fold or sealed['test_performer'] != reference['test_performer']
                    or sealed['val_performer'] != reference['val_performer']
                    or sealed['composition_overlap'] != reference['composition_overlap']
                    or len(sealed['composition_overlap']) != 30):
                raise ValueError('Fold identity or intended composition overlap changed')
            duplicates = {}
            performers = {}
            for role in ROLES:
                subset = [row for row in sealed['records'] if row['split'] == role]
                ids = reference['parts'][role]
                if [row['audio'] for row in subset] != [protocol['record_ids'][index] for index in ids]:
                    raise ValueError('Fold membership or order changed')
                for row, index in zip(subset, ids):
                    if (duplicates.setdefault(protocol['duplicate_ids'][index], role) != role
                            or performers.setdefault(row['performer'], role) != role):
                        raise ValueError('Duplicate or player leaked across fold roles')
            manifests[str(fold)] = dict(path=str(path), sha256=sha)
            rows[fold] = sealed['records']
        if len({read(meta['path'])['test_performer'] for meta in manifests.values()}) != len(FOLDS):
            raise ValueError('Expected five distinct Test performers')
        return manifests, rows

    def proof(self, **artifacts):
        result = {}
        for field, path in artifacts.items():
            result[field] = str(path)
            result[field+'_sha256'] = digest(path)
        return result

    def task(self, folder, mode, item, size, **extra):
        fold, width, scale, seed = item
        key = fit_key(*item)
        resource_check(self.monitor, self.out, self.config)
        manifest = self.manifests[str(fold)]
        if digest(self.registration) != self.reg_sha or digest(manifest['path']) != manifest['sha256']:
            raise ValueError('Registration or fold manifest changed')
        for path, sha in self.code.items():
            if digest(path) != sha:
                raise ValueError('Registered source changed: ' + path)
        folder.mkdir(parents=True, exist_ok=True)
        pin(folder/'request.json', dict(mode=mode, fit_id=key, fold=fold, width=width, scale=scale,
            seed=seed, batch_size=size, registration=str(self.registration), registration_sha256=self.reg_sha,
            manifest=manifest['path'], manifest_sha256=manifest['sha256'], **extra))
        receipt = folder/'report.json'
        if receipt.exists():
            result = read(receipt)
            if not result['complete']:
                raise ValueError('Incomplete task receipt: ' + str(receipt))
            return result
        if (folder/'stop.request').exists():
            raise InterruptedError('Worker stop flag needs reconciliation: ' + str(folder))
        if self.ledger['used_seconds'] >= CAP-120:
            raise InterruptedError('GPU limit approaching; preserving checkpoint')
        label = f'GuitarSet {fold:02d} | Mamba {width} {scale} | seed {seed} | B={size}'
        self.monitor.event('task_started', mode=mode, fit_id=key, task=str(folder))
        self.monitor.update(model=label, phase=f'{mode}: verifying inputs', fold=fold, width=width, scale=scale,
                            completed=0, total=0, epoch=None, batch=None, global_step=None, checkpoint=None,
                            last_checkpoint_at=None, worker_heartbeat=None, gpu_memory_bytes=None,
                            gpu_hours_used=self.ledger['used_seconds']/3600,
                            fits_completed=self.fit_count, evaluations_completed=self.eval_count)
        command = ['wsl.exe', '-d', self.config['wsl_distro'], '--cd', linux_path(PROJECT), '--exec',
                   '/opt/goat/bin/python', '-u', '-m', 'goat_stage.training.width_scales_worker',
                   '--output', linux_path(folder)]
        self.ledger.update(active=True, stage=str(folder.relative_to(self.out)), pid=os.getpid(),
                           clock='Windows QueryUnbiasedInterruptTime')
        atomic_json_save(self.ledger, self.ledger_path)
        previous = awake_seconds()

        def charge():
            nonlocal previous
            now = awake_seconds()
            self.ledger['used_seconds'] += max(0., now-previous)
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
                        raise InterruptedError('GPU limit approaching; preserving checkpoint')
                    resource_check(self.monitor, self.out, self.config)
                    progress = folder/'progress.json'
                    stats = read_json_shared(progress) if progress.exists() else {}
                    heartbeat = stats.pop('heartbeat', None)
                    stats.pop('model', None)
                    phase = stats.pop('phase', f'{mode}: verifying inputs')
                    hours = self.ledger['used_seconds']/3600
                    self.monitor.update(model=label, phase=f'{phase} | GPU {hours:.3f}/36 h',
                                        worker_pid=child.pid, worker_heartbeat=heartbeat, gpu_hours_used=hours, **stats)
                    time.sleep(.7)
                if child.returncode:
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
                raise RuntimeError('Worker still active; reconcile GPU ledger before restart')
        result = read(receipt)
        if not result['complete']:
            raise ValueError('Worker did not finish')
        self.monitor.event('task_finished', mode=mode, fit_id=key, task=str(folder))
        return result

    def pilot(self):
        attempts = []
        for size in BATCHES:
            measured = {}
            for width in WIDTHS:
                for scale in SCALES:
                    variant = f'w{width}_{scale}'
                    folder = self.out/'pilots'/f'batch{size:02d}'/variant
                    result = self.task(folder, 'pilot', (1, width, scale, SEEDS[0]), size)
                    report = folder/'report.json'
                    measured[variant] = dict(path=str(report), sha256=digest(report), **result)
            attempts.append(dict(batch_size=size, receipts=measured))
            if all(result['available'] for result in measured.values()):
                if not all(result['exact_cuda_resume'] for result in measured.values()):
                    raise ValueError('Exact CUDA resume not verified')
                estimates = {fit_key(*item): estimate(batch_counts(self.rows[item[0]], size),
                             measured[f'w{item[1]}_{item[2]}']) for item in FITS}
                used = self.ledger['used_seconds']
                predicted = sum(sum(cost.values()) for cost in estimates.values())
                forecast = used + MARGIN*predicted
                return dict(admitted=forecast <= ADMISSION, batch_size=size, attempts=attempts, forecasts=estimates,
                            estimated_remaining_seconds=predicted, forecast_total_seconds=forecast,
                            used_seconds=used, registration_sha256=self.reg_sha)
        return dict(admitted=False, batch_size=None, attempts=attempts, forecasts={}, forecast_total_seconds=None,
                    used_seconds=self.ledger['used_seconds'], registration_sha256=self.reg_sha)

    def fit(self, item, size, **proof):
        key = fit_key(*item)
        folder = self.out/'fits'/key
        result = self.task(folder, 'fit', item, size, **proof)
        if (result['trainable'] != result['parameters']
                or [row['epoch'] for row in result['history']] != list(range(1, EPOCHS+1))
                or result['chosen_epoch'] != max(result['history'], key=lambda row: row['metrics']['score'])['epoch']):
            raise ValueError('Fit history or trainable parameter mismatch: ' + key)
        report = folder/'report.json'
        best, last = (folder/f'{kind}_checkpoint.pt' for kind in ('best', 'last'))
        for checkpoint in (best, last):
            if digest(checkpoint) != result['checkpoints'][checkpoint.stem]['sha256']:
                raise ValueError('Checkpoint checksum changed: ' + str(checkpoint))
        self.fit_count += 1
        init = read(folder/'initialization.json')
        return dict(fold=item[0], width=item[1], scale=item[2], seed=item[3],
                    report=str(report), report_sha256=digest(report),
                    best_path=str(best), best_sha256=result['checkpoints'][best.stem]['sha256'],
                    last_path=str(last), last_sha256=result['checkpoints'][last.stem]['sha256'], **init)

    def run(self):
        path = self.out/'admission.json'
        if not path.exists():
            pin(path, self.pilot())
            gate = read(path)
            forecast = gate['forecast_total_seconds']
            message = 'Нет общего батча.' if forecast is None else f'Прогноз с запасом {forecast/3600:.2f} GPU-ч, B={gate["batch_size"]}.'
            journal(message + (' 60 обучений допущены.' if gate['admitted'] else ' Основная серия не допущена.'))
        admission = read(path)
        if admission['registration_sha256'] != self.reg_sha:
            raise ValueError('Admission registration mismatch')
        if not admission['admitted']:
            self.monitor.update(phase='Admission declined | pilot report pending')
            return
        size = admission['batch_size']
        proof = self.proof(admission=path)
        fits = {}
        for item in FITS:
            if item[1] != 128:
                break
            fits[fit_key(*item)] = self.fit(item, size, **proof)
        wide_path = self.out/'wide_admission.json'
        if not wide_path.exists():
            expected = admission['forecasts']
            calibration = max(1., statistics.median(read(fit['report'])['elapsed_seconds']/expected[key]['fit']
                                                    for key, fit in fits.items()))
            remaining = sum(cost['evaluate'] + (cost['fit'] if key not in fits else 0.)
                            for key, cost in expected.items()) * calibration
            used = self.ledger['used_seconds']
            forecast = used + MARGIN*remaining
            pin(wide_path, dict(admission_sha256=proof['admission_sha256'], estimated_remaining_seconds=remaining,
                                completed_compact=len(fits), cost_calibration=calibration, used_seconds=used,
                                forecast_total_seconds=forecast, admitted=forecast <= ADMISSION))
            journal(f'Готовы 30 запусков ширины 128. Прогноз с запасом {forecast/3600:.2f} GPU-ч.')
        wide = read(wide_path)
        if wide['admission_sha256'] != proof['admission_sha256']:
            raise ValueError('Second admission needs the initial registration')
        if not wide['admitted']:
            self.monitor.update(phase='Full-width admission declined | partial report pending')
            return
        proof.update(self.proof(wide_admission=wide_path))
        for item in FITS:
            if item[1] == 1792:
                fits[fit_key(*item)] = self.fit(item, size, **proof)
        for fold in FOLDS:
            for seed in SEEDS:
                matching = [record for record in fits.values() if (record['fold'], record['seed']) == (fold, seed)]
                if len({record['backbone_sha256'] for record in matching}) != 1:
                    raise ValueError('Shared initial weights differ across variants')
                for width in WIDTHS:
                    if len({record['model_sha256'] for record in matching if record['width'] == width}) != 1:
                        raise ValueError('Same-width pairs have different initial weights')
        registry = self.out/'final_registry.json'
        pin(registry, dict(fits=fits, registration_sha256=self.reg_sha,
                           admission_sha256=proof['admission_sha256'], wide_admission_sha256=proof['wide_admission_sha256']))
        proof.update(self.proof(registry=registry))
        evaluations = {}
        for item in FITS:
            key = fit_key(*item)
            folder = self.out/'evaluation'/key
            result = self.task(folder, 'evaluate', item, size, **proof)
            if result['registry_sha256'] != proof['registry_sha256']:
                raise ValueError('Different Test registry: ' + key)
            report = folder/'report.json'
            evaluations[key] = dict(path=str(report), sha256=digest(report))
            self.eval_count += 1
        done = self.out/'compute_complete.json'
        if not done.exists():
            pin(done, dict(registry_sha256=proof['registry_sha256'], evaluations=evaluations,
                           used_seconds=self.ledger['used_seconds']))
            journal(f'Готовы 60 обучений и оценок после реестра. Расход {self.ledger["used_seconds"]/3600:.2f} GPU-ч.')
        self.monitor.update(phase='Compute complete | report pending', completed=len(FITS), total=len(FITS),
                            unit='fits', fits_completed=len(FITS), evaluations_completed=len(FITS))


def main():
    argparse.ArgumentParser().parse_args()
    config = read(CONFIG)
    root = Path(config['data_root'])
    out = root/'guitarset'/ID
    directory = root/'monitors'/ID
    status = directory/'status.json'
    if status.exists():
        state = read_json_shared(status)
        if state['state'] in ('running', 'waiting') and alive(state['pid']):
            raise RuntimeError('Study already active')
    out.mkdir(exist_ok=True)
    with Monitor(directory, ID, gpu_limit_hours=36) as monitor, stage_logs(directory):
        with waiting_workflow_lease(root, ID, monitor), keep_awake():
            Study(root, out, config, monitor).run()


if __name__ == '__main__':
    main()
