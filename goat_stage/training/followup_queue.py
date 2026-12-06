"""Windows supervisor for the independently metered 24-hour follow-up."""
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
from .e2e_model import CORE, EPOCHS, SEEDS, WINDOW
from .followup_model import LOSS_WEIGHT, NAMES
from .probe_launcher import awake_seconds, linux_path
from .shared_status_reader import read_json_shared

ID = 'guitarset_followup_20261110'
MODULE = 'goat_stage.training.followup_worker'
CAP = 24*3600
ADMISSION = 22*3600
BASE = tuple((name, kind, seed) for name in NAMES for kind in ('pointwise','mamba') for seed in SEEDS)
CONTROLS = tuple((name, kind, seed) for name in NAMES for kind in ('mlp','conv') for seed in SEEDS)
POSITION = tuple((NAMES[1], 'position', seed) for seed in SEEDS)


def sha_map(paths):
    return {str(path): digest(path) for path in paths}


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def project_log(message):
    with (PROJECT/'PROJECT_LOG.md').open('a', encoding='utf-8') as stream:
        stream.write(f'\n- {stamp()}: {ID}. {message}\n')


class Run:
    def __init__(self, config, root, out, monitor):
        self.config, self.root, self.out, self.monitor = config, root, out, monitor
        self.prior = root/'guitarset/guitarset_e2e_20261110'
        self.goat = root/'goat/goat_e2e_20261109'
        self.manifests = self.prepare_manifests()
        modules = ('followup_queue','followup_worker','followup_model','guitarset_e2e_examples','e2e_model',
                   'e2e_worker','engine','core','artifact_io','gpu_worker','probe_launcher','shared_status_reader',
                   'official_backend','view_backend','graph_backend')
        paths = [Path(__file__).with_name(name+'.py') for name in modules]
        paths += [PROJECT/name for name in ('models.py','audio_utils.py','train_utils.py','process_monitor.py',
                  'workflow_lock.py','dev_architecture_train.py','experiment_runner.py','goat_stage/common.py')]
        self.code = sha_map(paths)
        self.reg_path = out/'registration.json'
        goat_request = read(self.goat/'fits/TruncatedFrequencyUNet_mamba_42/request.json')
        self.goat_manifest = Path(goat_request['manifest'])
        if digest(self.goat_manifest) != goat_request['manifest_sha256']:
            raise ValueError('Original GOAT manifest changed')
        self.refs = sha_map([self.goat/'registration.json', self.goat/'final_registry.json',
                             self.goat_manifest, self.prior/'final_registry.json', self.prior/'compute_complete.json',
                             self.prior/'sequence_cache/manifest.json', self.protocol_path, *self.manifests.values()])
        registered = dict(code=self.code, source_sha256=self.refs, manifests={str(k):sha_map([v]) for k,v in self.manifests.items()},
                          train=dict(epochs=EPOCHS, seeds=list(SEEDS), batch_size=16, window=WINDOW, core=CORE,
                                     lr=.0003, wd=0, dtype='float32', loss_weight=LOSS_WEIGHT,
                                     backend='official_reference_graphs', optimizer='AdamW'),
                          series=dict(transfer=dict(folds=list(self.manifests), fits=[list(x) for x in BASE]),
                                      controls=dict(folds=[1], fits=[list(x) for x in CONTROLS]),
                                      position=dict(folds=[1], fits=[list(x) for x in POSITION])),
                          budget_hours=24, admission_hours=22, overhead=1.3,
                          driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'], text=True).strip(),
                          wsl=config['wsl_distro'])
        pin(self.reg_path, registered)
        self.reg_sha = digest(self.reg_path)
        self.ledger_path = out/'gpu_budget_24h.json'
        if not self.ledger_path.exists():
            pin(self.ledger_path, dict(active=False, used_seconds=0., limit_seconds=CAP))
        self.ledger = read(self.ledger_path)
        if self.ledger['active'] or self.ledger['limit_seconds'] != CAP or not (0 <= self.ledger['used_seconds'] <= CAP):
            raise ValueError('GPU ledger needs audit before continuing')
        self.done = {}

    def prepare_manifests(self):
        self.protocol_path = self.root/'weekly/real_audio_20261018/performer_protocol.json'
        source_path = self.root/'guitarset/prepared_precision_v2/manifest.json'
        protocol = read(self.protocol_path)
        source = read(source_path)
        previous = read(self.prior/'sequence_cache/manifest.json')
        for key, path in (('source', source_path), ('split', self.protocol_path)):
            if digest(path) != previous['identity'][key+'_sha256']:
                raise ValueError('Source or split changed')
        if protocol['record_ids'] != [r['audio_path'] for r in source['records']]:
            raise ValueError('Performer protocol order changed')
        converted = {r['audio']: r for r in previous['records']}
        if set(converted) != set(protocol['record_ids']) or len(converted) != 357:
            raise ValueError('Converted cache coverage changed')
        target = self.out/'manifests'
        target.mkdir(exist_ok=True)
        manifests = {}
        for fold in protocol['folds'][1:]:
            number = fold['fold']
            rows = []
            duplicates = {}
            assigned = set()
            for role in ('train','val','test'):
                for idx in fold['parts'][role]:
                    row = converted[protocol['record_ids'][idx]]
                    performer = row['performer']
                    expected = 'test' if performer == fold['test_performer'] else 'val' if performer == fold['val_performer'] else 'train'
                    if (idx in assigned or expected != role or
                            duplicates.setdefault(protocol['duplicate_ids'][idx], role) != role):
                        raise ValueError('Track, performer or exact duplicate leaks between splits')
                    assigned.add(idx)
                    rows.append(dict(row, split=role))
            if len(assigned) + len(fold['excluded']) != 357 or len(fold['composition_overlap']) != 30:
                raise ValueError('Fold split coverage changed')
            path = target/f'fold{number:02d}.json'
            pin(path, dict(records=rows, fold=number, val_performer=fold['val_performer'],
                           test_performer=fold['test_performer'], composition_overlap=fold['composition_overlap']))
            manifests[number] = path
        if tuple(manifests) != (1,2,3,4,5):
            raise ValueError('Expected five established remaining folds')
        return manifests

    def audit_code(self):
        for path, sha in (self.code | self.refs).items():
            if digest(path) != sha:
                raise ValueError('Registered input changed: '+path)

    def task(self, folder, *, fold, series, mode, model, kind, seed, **extra):
        resource_check(self.monitor, self.out, self.config)
        self.audit_code()
        manifest = self.goat_manifest if mode == 'diagnostic' else self.manifests[fold]
        folder.mkdir(parents=True, exist_ok=True)
        request = dict(manifest=str(manifest), manifest_sha256=digest(manifest), registration_sha256=self.reg_sha,
                       batch_size=16, fold=fold, series=series, mode=mode, model=model, kind=kind, seed=seed, **extra)
        pin(folder/'request.json', request)
        report = folder/'report.json'
        if report.exists():
            data = read(report)
            if not data['complete']:
                raise ValueError('Incomplete task receipt: '+str(report))
            return data
        if (folder/'stop.request').exists():
            raise InterruptedError('Worker stop is pending: '+str(folder))
        if self.ledger['used_seconds'] >= CAP-120:
            raise InterruptedError('GPU time limit reached')
        phase = f'{series} · fold {fold:02d}'
        label = f'{phase} · {model} · {kind} · seed {seed}'
        self.monitor.event('task_started', task=str(folder), series=series, fold=fold)
        self.monitor.update(model=label, phase='Opening worker', completed=0,total=0,
                            epoch=None,batch=None,global_step=None,last_checkpoint_at=None)
        command = ['wsl','-d',self.config['wsl_distro'],'--cd',linux_path(PROJECT),'--exec','/opt/goat/bin/python',
                   '-u','-m',MODULE,'--output',linux_path(folder)]
        self.ledger.update(active=True, stage=str(folder.relative_to(self.out)), pid=os.getpid(),
                           clock='Windows QueryUnbiasedInterruptTime')
        atomic_json_save(self.ledger,self.ledger_path)
        previous = awake_seconds()

        def charge():
            nonlocal previous
            now = awake_seconds()
            self.ledger['used_seconds'] += max(0., now-previous)
            previous = now
            atomic_json_save(self.ledger,self.ledger_path)

        child = None
        orphan = False
        try:
            with (folder/'worker.stdout.log').open('ab') as stdout, (folder/'worker.stderr.log').open('ab') as stderr:
                child = subprocess.Popen(command,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                while child.poll() is None:
                    charge()
                    if self.ledger['used_seconds'] >= CAP-120:
                        raise InterruptedError('GPU time limit reached; preserving checkpoint')
                    resource_check(self.monitor,self.out,self.config)
                    progress = folder/'progress.json'
                    status = read_json_shared(progress) if progress.exists() else {}
                    beat = status.pop('heartbeat',None)
                    status.pop('model',None)
                    action = status.pop('phase','Opening worker')
                    hours = self.ledger['used_seconds']/3600
                    self.monitor.update(model=label, phase=f'{action} · GPU {hours:.2f}/24 h',
                                        gpu_hours_used=hours, worker_pid=child.pid, worker_heartbeat=beat,
                                        series=series, fold=fold, **status)
                    time.sleep(.6)
                if child.returncode:
                    raise RuntimeError('Worker failed. Read '+str(folder/'worker.stderr.log'))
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
                raise RuntimeError('Worker stop not acknowledged; GPU ledger requires audit')
        self.monitor.event('task_finished', task=str(folder), series=series, fold=fold)
        return read(report)

    def pilot(self, series, pairs):
        results = {}
        for model, kind in pairs:
            folder = self.out/'pilots'/f'{model}_{kind}'
            receipt = self.task(folder, fold=1, series=series, mode='pilot', model=model,kind=kind,seed=42)
            if not receipt['exact_cuda_resume'] or not receipt['complete']:
                raise ValueError('Exact CUDA resume probe failed')
            results[model,kind] = receipt
        return results

    def historical_estimates(self):
        registry = read(self.prior/'final_registry.json')['fits']
        evaluated = read(self.prior/'compute_complete.json')['evaluations']
        estimates = {}
        for model, kind, seed in BASE:
            key = f'{model}_{kind}_{seed}'
            fit, ev = registry[key], evaluated[key]
            if digest(fit['report']) != fit['report_sha256'] or digest(ev['path']) != ev['sha256']:
                raise ValueError('Historical cost receipt changed')
            cost = (read(fit['report'])['elapsed_seconds'], read(ev['path'])['elapsed_seconds'])
            current = estimates.get((model, kind), (0.,0.))
            estimates[model,kind] = tuple(max(a,b) for a,b in zip(current,cost))
        return estimates

    def admit(self, directory, estimates, fits, diagnostic_seconds=0.):
        directory.mkdir(parents=True,exist_ok=True)
        path = directory/'admission.json'
        if path.exists():
            receipt = read(path)
            if receipt['registration_sha256'] != self.reg_sha:
                raise ValueError('Admission registration mismatch')
            return receipt['admitted']
        seconds = diagnostic_seconds+sum(sum(estimates[m,k]) for m,k,s in fits)
        used = self.ledger['used_seconds']
        admitted = used+1.3*seconds <= ADMISSION
        pin(path,dict(admitted=admitted, used_seconds=used, estimated_seconds=seconds,
                      forecast_total_seconds=used+1.3*seconds, registration_sha256=self.reg_sha))
        return admitted

    def cohort(self, series, fold, planned):
        directory = self.out/series/f'fold{fold:02d}'
        fits = {}
        for model, kind, seed in planned:
            key = f'{model}_{kind}_{seed}'
            folder = directory/'fits'/key
            result = self.task(folder, fold=fold, series=series, mode='fit',model=model,kind=kind,seed=seed)
            if len(result['history']) != 5 or result['parameters'] != result['trainable']:
                raise ValueError('Fit is incomplete')
            for ckpt, receipt in result['checkpoints'].items():
                if digest(folder/(ckpt+'.pt')) != receipt['sha256']:
                    raise ValueError('Checkpoint digest mismatch')
            best = folder/'best_checkpoint.pt'
            fits[key] = dict(model=model,kind=kind,seed=seed,best_path=str(best),best_sha256=digest(best),
                             report=str(folder/'report.json'),report_sha256=digest(folder/'report.json'),
                             backbone_sha256=read(folder/'initialization.json')['backbone_sha256'],
                             common_sha256=result['common_sha256'], model_sha256=result['model_sha256'])
        for key, fit in fits.items():
            model, seed = fit['model'],fit['seed']
            if series == 'transfer':
                partner = fits[f'{model}_pointwise_{seed}']
                if fit['backbone_sha256'] != partner['backbone_sha256']:
                    raise ValueError('Backbone initialization differs')
            else:
                partner = read(self.out/'transfer/fold01/final_registry.json')['fits'][f'{model}_mamba_{seed}']
                if fit['common_sha256'] != partner['common_sha256']:
                    raise ValueError('Shared layers differ')
                if series == 'position' and fit['model_sha256'] != partner['model_sha256']:
                    raise ValueError('Position-loss pair initialization differs')
        reg = directory/'final_registry.json'
        pin(reg,dict(fits=fits, series=series, fold=fold, registration_sha256=self.reg_sha))
        reg_sha = digest(reg)
        evaluations = {}
        for key, fit in fits.items():
            folder = directory/'evaluation'/key
            result = self.task(folder, fold=fold, series=series, mode='evaluate', model=fit['model'],
                               kind=fit['kind'],seed=fit['seed'],registry=str(reg),registry_sha256=reg_sha,fit_id=key)
            if not result['complete'] or result['registry_sha256'] != reg_sha:
                raise ValueError('Evaluation does not match cohort registry')
            report = folder/'report.json'
            evaluations[key] = dict(path=str(report), sha256=digest(report))
        marker = directory/'compute_complete.json'
        pin(marker,dict(evaluations=evaluations,registry_sha256=reg_sha))
        self.done[f'{series}/fold{fold:02d}'] = dict(path=str(marker),sha256=digest(marker))
        if not (directory/'logged.json').exists():
            project_log(f'{series}, фолд {fold:02d}: {len(fits)} обучений и оценок, реестр закреплён до Test. Расход {self.ledger["used_seconds"]/3600:.2f} GPU-ч.')
            pin(directory/'logged.json',dict(logged=True))
        self.monitor.event('cohort_completed',series=series,fold=fold,fits=len(fits))

    def goat_diagnostics(self):
        prior = read(self.goat/'final_registry.json')['fits']
        diagnostics = {}
        for _,kind,seed in (pair for pair in BASE if pair[0] == NAMES[1]):
            key = f'{NAMES[1]}_{kind}_{seed}'
            source = prior[key]
            folder = self.out/'goat_validation'/key
            self.task(folder, fold=0,series='goat_validation',mode='diagnostic',model=NAMES[1],kind=kind,seed=seed,
                      prior_registration_sha256=digest(self.goat/'registration.json'),
                      best_path=source['best_path'],best_sha256=source['best_sha256'])
            diagnostics[key] = sha_map([folder/'report.json'])
        path = self.out/'goat_validation/compute_complete.json'
        pin(path,diagnostics)
        self.done['goat_validation'] = dict(path=str(path),sha256=digest(path))

    def finish(self, pending):
        pin(self.out/'compute_complete.json',dict(cohorts=self.done,pending=pending,registration_sha256=self.reg_sha,
                                                  used_seconds=self.ledger['used_seconds']))
        self.monitor.update(phase='Compute complete · report pending' if not pending else 'Budget gate · report pending',
                            completed=len(self.done),total=8,unit='cohorts',pending=pending)

    def run(self):
        base_pilots = self.pilot('transfer_pilot',list(dict.fromkeys((m,k) for m,k,s in BASE)))
        empirical = self.historical_estimates()
        baseline = {key: tuple(max(x,y) for x,y in zip(empirical[key], (p['fit_seconds'],p['evaluation_seconds'])))
                    for key,p in base_pilots.items()}
        for fold in self.manifests:
            if not self.admit(self.out/'transfer'/f'fold{fold:02d}',baseline,BASE):
                return self.finish([*[f'transfer/fold{f:02d}' for f in range(fold,6)],'controls/fold01','position/fold01','goat_validation'])
            self.cohort('transfer',fold,BASE)
        if self.ledger['used_seconds'] >= ADMISSION:
            return self.finish(['controls/fold01','position/fold01','goat_validation'])
        controls = self.pilot('controls_pilot',list(dict.fromkeys((m,k) for m,k,s in CONTROLS)))
        estimates = {key: (p['fit_seconds'],p['evaluation_seconds']) for key,p in controls.items()}
        if not self.admit(self.out/'controls/fold01',estimates,CONTROLS):
            return self.finish(['controls/fold01','position/fold01','goat_validation'])
        self.cohort('controls',1,CONTROLS)
        if self.ledger['used_seconds'] >= ADMISSION:
            return self.finish(['position/fold01','goat_validation'])
        position = self.pilot('position_pilot',[(NAMES[1],'position')])
        estimates = {key: (p['fit_seconds'],p['evaluation_seconds']) for key,p in position.items()}
        if not self.admit(self.out/'position/fold01',estimates,POSITION,diagnostic_seconds=1800):
            return self.finish(['position/fold01','goat_validation'])
        self.goat_diagnostics()
        self.cohort('position',1,POSITION)
        self.finish([])


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    config = read(CONFIG)
    root = Path(config['data_root'])
    out = root/'guitarset'/ID
    directory = root/'monitors'/ID
    status = directory/'status.json'
    if status.exists():
        last = read(status)
        if last['state'] in ('running','waiting') and alive(last['pid']):
            raise RuntimeError('The follow-up is already active')
    out.mkdir(exist_ok=True)
    with Monitor(directory,'guitarset_followup',gpu_limit_hours=24) as monitor, stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],ID,monitor), keep_awake():
            Run(config,root,out,monitor).run()


if __name__ == '__main__':
    main()

