"""Authorized budget extension for the registered GuitarSet width/scale cohort."""
import argparse
from datetime import datetime
import math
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
from .width_scales_experiment import Study
from .width_scales_protocol import FITS, FOLDS, ID as PILOT_ID, MARGIN, SCALES, SEEDS, WIDTHS, fit_key

ID = PILOT_ID + '_run_v2'
CAP = 39 * 3600
ADMISSION = 37 * 3600


def journal(message):
    stamp = datetime.now().astimezone().isoformat(timespec='seconds')
    with (PROJECT/'PROJECT_LOG.md').open('a', encoding='utf-8') as stream:
        stream.write(f'\n- {stamp}: {ID}. {message}\n')


class AuthorizedStudy(Study):
    def __init__(self, data, output, config, monitor):
        self.out, self.config, self.monitor = output, config, monitor
        self.fit_count = self.eval_count = 0
        pilot = data/'guitarset'/PILOT_ID
        parent_path = pilot/'registration.json'
        gate_path = pilot/'admission.json'
        old_meter_path = pilot/'gpu_budget_36h.json'
        original = read(parent_path)
        gate = read(gate_path)
        old_meter = read(old_meter_path)
        if (gate['registration_sha256'] != digest(parent_path) or gate['admitted']
                or gate['batch_size'] != 16 or old_meter['active']
                or old_meter['limit_seconds'] != original['budget']['hard_seconds']
                or not math.isclose(old_meter['used_seconds'], gate['used_seconds'], rel_tol=0, abs_tol=1)):
            raise ValueError('Original pilot registration or budget requires reconciliation')
        if (pilot/'final_registry.json').exists() or any(pilot.glob('fits/*')) or any(pilot.glob('evaluation/*')):
            raise ValueError('Unexpected original fit or evaluation')
        expected = {fit_key(*fit) for fit in FITS}
        if set(original['fits']) != expected or set(gate['forecasts']) != expected:
            raise ValueError('Unexpected cohort or forecast')
        self.manifests, self.rows = self.verify_folds(data)
        if self.manifests != original['manifests'] or config['wsl_distro'] != original['env']['wsl']:
            raise ValueError('Original manifest or environment changed')
        gpu_driver = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                              '--format=csv,noheader'], text=True).strip()
        if gpu_driver != original['env']['gpu_driver']:
            raise ValueError('Registered GPU or driver changed')
        self.code = dict(original['code'])
        for path, sha in self.code.items():
            if digest(path) != sha:
                raise ValueError('Registered source changed: ' + path)
        candidate = next(attempt for attempt in gate['attempts'] if attempt['batch_size'] == gate['batch_size'])
        if set(candidate['receipts']) != {f'w{width}_{scale}' for width in WIDTHS for scale in SCALES}:
            raise ValueError('Missing pilot receipt')
        source_paths = {str(path): digest(path) for path in (parent_path, gate_path, old_meter_path)}
        for receipt in candidate['receipts'].values():
            path = Path(receipt['path'])
            payload = read(path)
            if (digest(path) != receipt['sha256'] or not payload['complete']
                    or not payload['available'] or not payload['exact_cuda_resume']):
                raise ValueError('Invalid pilot receipt: ' + str(path))
            source_paths[str(path)] = receipt['sha256']
            request = path.with_name('request.json')
            facts = read(request)
            if facts['registration_sha256'] != gate['registration_sha256'] or facts['batch_size'] != gate['batch_size']:
                raise ValueError('Pilot request identity changed')
            source_paths[str(request)] = digest(request)
        entrypoint = Path(__file__).resolve()
        self.code[str(entrypoint)] = digest(entrypoint)
        self.sources = source_paths
        registration = dict(original, id=ID, code=self.code, pilot_sources=self.sources,
                            budget=dict(original['budget'], hard_seconds=CAP, admission_seconds=ADMISSION),
                            ledger_file='gpu_budget_39h.json', carried_gpu_seconds=old_meter['used_seconds'])
        self.registration = output/'registration.json'
        pin(self.registration, registration)
        self.reg_sha = digest(self.registration)
        remaining = sum(sum(forecast.values()) for forecast in gate['forecasts'].values())
        used = old_meter['used_seconds']
        forecast = used + MARGIN*remaining
        if not math.isclose(forecast, gate['forecast_total_seconds'], rel_tol=0, abs_tol=1):
            raise ValueError('Unexpected pilot duration estimate')
        self.gate_path = output/'admission.json'
        pin(self.gate_path, dict(gate, admitted=forecast <= ADMISSION, registration_sha256=self.reg_sha,
                                used_seconds=used, forecast_total_seconds=forecast))
        self.ledger_path = output/'gpu_budget_39h.json'
        if not self.ledger_path.exists():
            pin(self.ledger_path, dict(active=False, used_seconds=used, limit_seconds=CAP))
            journal(f'Пользователь разрешил основную серию. Допуск 37 GPU-ч, предел 39 ч. '
                    f'Четыре пилота перенесены с расходом {used/60:.2f} GPU-мин, прогноз {forecast/3600:.2f} GPU-ч.')
        self.ledger = read(self.ledger_path)
        if self.ledger['active'] or self.ledger['limit_seconds'] != CAP or not used <= self.ledger['used_seconds'] <= CAP:
            raise ValueError('GPU budget requires reconciliation')

    def task(self, folder, mode, item, size, **extra):
        fold, width, scale, seed = item
        key = fit_key(*item)
        resource_check(self.monitor, self.out, self.config)
        manifest = self.manifests[str(fold)]
        if digest(self.registration) != self.reg_sha or digest(manifest['path']) != manifest['sha256']:
            raise ValueError('Registration or fold manifest changed')
        for path, sha in (self.code | self.sources).items():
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
                    self.monitor.update(model=label, phase=f'{phase} | GPU {hours:.3f}/39 h',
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

    def run(self):
        admission = read(self.gate_path)
        if admission['registration_sha256'] != self.reg_sha or not admission['admitted']:
            raise ValueError('Authorized admission is invalid or estimate exceeds 37 GPU-hours')
        size = admission['batch_size']
        proof = self.proof(admission=self.gate_path)
        fits = {}
        for item in FITS:
            if item[1] == 128:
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
            journal(f'Готовы 30 запусков ширины 128. Пересчитанный прогноз с запасом {forecast/3600:.2f} GPU-ч.')
        wide = read(wide_path)
        if wide['admission_sha256'] != proof['admission_sha256']:
            raise ValueError('Full-width admission identity differs')
        if not wide['admitted']:
            self.monitor.update(phase='Full-width admission declined | partial report pending')
            return
        proof.update(self.proof(wide_admission=wide_path))
        for item in FITS:
            if item[1] == 1792:
                fits[fit_key(*item)] = self.fit(item, size, **proof)
        for fold in FOLDS:
            for seed in SEEDS:
                rows = [fit for fit in fits.values() if (fit['fold'],fit['seed']) == (fold,seed)]
                if len({fit['backbone_sha256'] for fit in rows}) != 1:
                    raise ValueError('Shared initial weights differ across widths')
                for width in WIDTHS:
                    if len({fit['model_sha256'] for fit in rows if fit['width'] == width}) != 1:
                        raise ValueError('Paired initial weights differ across feature sets')
        registry = self.out/'final_registry.json'
        pin(registry, dict(fits=fits, registration_sha256=self.reg_sha, admission_sha256=proof['admission_sha256'],
                           wide_admission_sha256=proof['wide_admission_sha256']))
        proof.update(self.proof(registry=registry))
        evaluations = {}
        for item in FITS:
            key = fit_key(*item)
            folder = self.out/'evaluation'/key
            result = self.task(folder, 'evaluate', item, size, **proof)
            if result['registry_sha256'] != proof['registry_sha256']:
                raise ValueError('Different Test registry: ' + key)
            receipt = folder/'report.json'
            evaluations[key] = dict(path=str(receipt), sha256=digest(receipt))
            self.eval_count += 1
        done = self.out/'compute_complete.json'
        if not done.exists():
            pin(done, dict(registry_sha256=proof['registry_sha256'], evaluations=evaluations,
                           used_seconds=self.ledger['used_seconds']))
            journal(f'Готовы 60 обучений и оценок. Расход {self.ledger["used_seconds"]/3600:.2f} GPU-ч.')
        self.monitor.update(phase='Compute complete | report pending', completed=len(FITS), total=len(FITS),
                            unit='fits', fits_completed=len(FITS), evaluations_completed=len(FITS))


def main():
    argparse.ArgumentParser().parse_args()
    config = read(CONFIG)
    data = Path(config['data_root'])
    output = data/'guitarset'/ID
    directory = data/'monitors'/ID
    status = directory/'status.json'
    if status.exists():
        state = read_json_shared(status)
        if state['state'] in ('running','waiting') and alive(state['pid']):
            raise RuntimeError('Study already active')
    output.mkdir(exist_ok=True)
    with Monitor(directory, ID, gpu_limit_hours=39) as monitor, stage_logs(directory):
        with waiting_workflow_lease(data, ID, monitor), keep_awake():
            AuthorizedStudy(data, output, config, monitor).run()


if __name__ == '__main__':
    main()
