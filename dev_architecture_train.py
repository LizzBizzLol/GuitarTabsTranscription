"""Five-epoch Dev architecture queue, followed by frozen-model diagnostics."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import math
import os
from pathlib import Path
import time

import torch
import models
from audio_utils import atomic_json_save, atomic_torch_save, file_identity
from dev_architecture_pilot import MODEL_ORDER, PARAMETERS, SETTINGS, acceptance_tests, checked_selection, pin_identity
from dev_diagnostics import checkpoint_model, evaluate_strings
from dev_lr_trial import train_trial_model
from dev_training import project_event
from experiment_runner import chunk_datasets, load_config, seed_all, stage_logs
from packed_dataset import PackedDataset, sha256, source_identities
from process_monitor import Monitor, alive, read_json_snapshot, require_space
from profile_workflow import tensor_digest
from training_artifacts import compare_histories, fixed_validation_samples
from workflow_lock import waiting_workflow_lease

PROJECT = Path(__file__).parent
CORE = ('models.py','dev_architecture_pilot.py','architecture_pilot_report.py','dev_pilot.py',
        'dataset.py','packed_dataset.py','audio_utils.py','train_utils.py','visualizer.py',
        'training_artifacts.py','experiment_runner.py','workflow_lock.py')
CODE = (*CORE,'dev_architecture_train.py','architecture_external.py','architecture_training_report.py',
        'dev_lr_trial.py','dev_training.py','dev_diagnostics.py','dev_audio_examples.py',
        'guitarset_evaluation.py','guitarset_evaluation_report.py','next_stage_report.py',
        'process_monitor.py','profile_workflow.py','benchmark_workflow.py')


@contextmanager
def keep_awake():
    """Hold only an execution request; never change the saved Windows power plan."""
    if os.name != 'nt':
        yield
        return
    call = ctypes.windll.kernel32.SetThreadExecutionState
    call.argtypes = [ctypes.c_uint]
    call.restype = ctypes.c_uint
    if not call(0x80000001):
        raise OSError('Cannot hold Windows system execution request')
    try:
        yield
    finally:
        call(0x80000000)


def check_stop(monitor):
    monitor.update()
    if monitor.stopping():
        raise InterruptedError('Architecture training queue stopped; committed results retained')


def pin_initial_weights(folder, name):
    seed_all(42)
    model = getattr(models,name)()
    expected = tensor_digest(model.state_dict())
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'initial_weights.pt'
    if path.exists():
        if tensor_digest(torch.load(path,weights_only=True,map_location='cpu')) != expected:
            raise ValueError('Pinned initial weights changed')
    else:
        atomic_torch_save(model.state_dict(),path)
    return expected


def validate_pilot(config, source):
    root = Path(config['root'])/'dev'/'architecture_pilots'/config['pilot_attempt']
    identity = read_json_snapshot(root/'identity.json')
    report = read_json_snapshot(root/'report.json')
    if not report.get('complete') or report['batch_size'] != 256 or report['settings'] != SETTINGS:
        raise ValueError('Completed compatible batch256 architecture pilots required')
    if [r['model'] for r in report['reports']] != list(MODEL_ORDER):
        raise ValueError('Architecture pilot model sequence incomplete')
    for key in ('root','seed','device','chunks','group_aliases','artifact_examples','dataset_runtime','learning_rate'):
        if identity['config'].get(key) != config.get(key):
            raise ValueError('Pilot configuration changed: '+key)
    for name in CORE:
        if sha256(PROJECT/name) != identity['code'][name]:
            raise ValueError('Pilot code changed: '+name+'; repeat pilot')
    if sha256(config['chunks'][0]['manifest']) != identity['manifest_sha256'] or sha256(config['artifact_examples']) != identity['examples_sha256']:
        raise ValueError('Pilot manifest/fixed examples changed')
    reference = read_json_snapshot(root/'selection.json')
    checked_selection(source, reference)
    audit = read_json_snapshot(root/'audit.json')
    if not audit.get('complete'):
        raise ValueError('Completed pilot integrity audit required')
    audited = {r['model']:r for r in audit['findings']}
    from dev_pilot import FrameSelection
    for split in ('train','val'):
        if FrameSelection(source[split],reference['indices'][split]).checkpoint_signature != identity['signatures'][split]:
            raise ValueError('Pilot selected-data signature changed')
    for row in report['reports']:
        if (row['model'] not in audited or sha256(row['checkpoint']) != audited[row['model']]['checkpoint_sha256'] or
                not audited[row['model']]['export_rng_bn_modes_unchanged']):
            raise ValueError('Pilot checkpoint differs from its completed integrity audit')
        model = getattr(models,row['model'])()
        state = torch.load(row['checkpoint'],weights_only=True,map_location='cpu')
        old = state['training_config']
        groups = [{k:v for k,v in g.items() if k != 'params'} for g in torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=0.).param_groups]
        if (not row['resume_verified'] or not row['completed_restore_verified'] or state['epoch'] != 1 or state['next_batch'] != 0 or
                state['global_step'] != 128 or len(state['history']) != 1 or old['model'] != repr(model) or
                old['batch_size'] != 256 or old['seed'] != 42 or old['silence_weight'] != .1 or old['device'] != config['device'] or
                old['optimizer'] != 'torch.optim.adam.Adam' or old['optimizer_config'] != groups or
                any(old[s] != identity['signatures'][s] for s in ('train','val'))):
            raise ValueError('Pilot checkpoint architecture/settings/budget incompatible')
        model.load_state_dict(state['model_state_dict'],strict=True)
        if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError('Nonfinite pilot state')
        if sum(p.numel() for p in model.parameters()) != PARAMETERS[row['model']]:
            raise ValueError('Pilot parameter count mismatch')
    return report


def reference_files(config):
    root = Path(config['root'])
    files = []
    for experiment, wd in ((config['reference_experiment'],0.),(config['wd_reference_experiment'],.0001)):
        folder = root/'dev'/'experiments'/experiment
        report = read_json_snapshot(folder/'report.json')
        if not report['complete'] or len(report['reports']) != 4:
            raise ValueError('Completed four-model reference required')
        files += [folder/'report.json',folder/'experiment.json',folder/'per_string.json']
        for row in report['reports']:
            if not row['complete'] or len(row['history']) != 5:
                raise ValueError('Incomplete reference training budget')
            for kind in ('best','last'):
                path = folder/row['model']/f'{kind}_checkpoint.pt'
                state = torch.load(path,weights_only=True,map_location='cpu')
                if (state['next_batch'] != 0 or (kind=='last' and (state['epoch']!=5 or state['global_step']!=30715)) or
                        any(g['lr']!=.0003 or g['weight_decay']!=wd for g in state['optimizer_state_dict']['param_groups'])):
                    raise ValueError('Reference budget/LR/weight-decay differs from comparison cohort')
                files.append(path)
    external = root/'guitarset'/'evaluations'/config['guitarset_reference']
    files += [external/n for n in ('report.json','identity.json','fixed_examples.json','bootstrap_draws.json')]
    pilot = root/'dev'/'architecture_pilots'/config['pilot_attempt']
    files += [pilot/n for n in ('report.json','identity.json','selection.json','audit.json')]
    files += [Path(r['checkpoint']) for r in read_json_snapshot(pilot/'report.json')['reports']]
    return {str(p):sha256(p) for p in files}


def ensure_files(files):
    for name, expected in files.items():
        if sha256(name) != expected:
            raise ValueError('Pinned source/report/checkpoint changed: '+name)


def cpu_audit(folder, reports, signatures, *, train_length, batch_size=256):
    findings = []
    for row in reports:
        name = row['model']
        states = {}
        for kind in ('best','last'):
            path = folder/name/f'{kind}_checkpoint.pt'
            model, state = checkpoint_model(path,name,signatures,last=kind=='last')
            old = state['training_config']
            groups = state['optimizer_state_dict']['param_groups']
            if (old['batch_size'] != batch_size or old['seed'] != 42 or old['silence_weight'] != .1 or
                    any(g['lr'] != .0003 or g['weight_decay'] != 0 for g in groups) or
                    not state['optimizer_state_dict']['state']):
                raise ValueError('Checkpoint training settings/Adam state changed')
            for values in state['optimizer_state_dict']['state'].values():
                if any(isinstance(v,torch.Tensor) and not torch.isfinite(v).all() for v in values.values()):
                    raise ValueError('Nonfinite saved Adam state')
            if state['global_step'] != state['epoch']*math.ceil(train_length/batch_size):
                raise ValueError('Checkpoint budget/global_step mismatch')
            states[kind] = state
        last, best = states['last'], states['best']
        if (last['history'] != row['history'] or best['history'][-1]['validation'] != row['best'] or
                row['best_epoch'] != best['epoch'] or row['last'] != last['history'][-1]['validation'] or
                best['history'] != last['history'][:best['epoch']]):
            raise ValueError('Checkpoint/report history differs')
        maximum = max(h['validation']['active_f1'] for h in last['history'])
        if row['best']['active_f1'] != maximum:
            raise ValueError('Best checkpoint was not selected by Dev Val F1')
        curve = read_json_snapshot(folder/name/'artifacts'/'curves.json')
        if curve['history'] != last['history']:
            raise ValueError('Curves do not match checkpoint history')
        lines = (folder/name/'step_loss.jsonl').read_text(encoding='utf-8').splitlines()
        steps = [__import__('json').loads(line) for line in lines]
        if not steps or steps[-1]['step'] != last['global_step'] or len({r['step'] for r in steps}) != len(steps):
            raise ValueError('Step loss log has invalid committed cursor')
        if [r['step'] for r in steps] != sorted(r['step'] for r in steps) or any(not math.isfinite(r['loss']) for r in steps):
            raise ValueError('Step loss log is unordered or nonfinite')
        findings.append(dict(model=name,last_step=last['global_step'],best_epoch=best['epoch'],
                             checkpoint_hashes={k:sha256(folder/name/f'{k}_checkpoint.pt') for k in ('best','last')}))
    return dict(complete=True,findings=findings,no_training=True)


def train_queue(config, parent, experiment_id):
    if (not experiment_id or Path(experiment_id).name != experiment_id or not experiment_id.startswith('dev_architectures_lr0003_seed42_')):
        raise ValueError('A path-safe architecture experiment ID is required')
    if (config.get('learning_rate') != .0003 or config.get('epochs') != 5 or config.get('seed') != 42 or
            config.get('checkpoint_every_steps') != 1000 or config.get('weight_decay') != 0 or
            len(config['chunks']) != 1 or config['chunks'][0]['id'] != 'synthtab_dev'):
        raise ValueError('Approved five-epoch isolated Dev configuration required')
    root = Path(config['root']); folder = root/'dev'/'experiments'/experiment_id
    folder.mkdir(parents=True,exist_ok=True)
    with waiting_workflow_lease(root,'dev_architecture_train',parent), keep_awake():
        require_space(root,reserve_gib=config.get('reserve_gib',100))
        if config['device']=='cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA unavailable; approved experiment cannot fall back to CPU')
        acceptance_tests(folder,parent)
        check_stop(parent)
        parent.update(total=0,phase='Check Dev data and completed architecture pilots')
        source = chunk_datasets(config['chunks'][0],config,include_test=False)
        pilot = validate_pilot(config,source)
        if len(source['train']) != 1572472 or len(source['val']) != 200261:
            raise ValueError('Full approved Dev Train/Val lengths changed')
        data = {}
        try:
            for split in ('train','val'):
                data[split] = PackedDataset(source[split],root/'dev'/'packed'/split/'manifest.json')
            if data['train'].group_ids & data['val'].group_ids:
                raise ValueError('Train/Val group leakage')
            identity = dict(config=config,settings=dict(lr=.0003,weight_decay=0.,epochs=5,batch_size=256,seed=42,precision='float32',context_frames=1),
                            signatures={s:d.checkpoint_signature for s,d in data.items()},
                            sources={s:source_identities(d) for s,d in source.items()},
                            manifest=file_identity(config['chunks'][0]['manifest']),manifest_sha256=sha256(config['chunks'][0]['manifest']),
                            examples=file_identity(config['artifact_examples']),examples_sha256=sha256(config['artifact_examples']),
                            packed={s:file_identity(d.path) for s,d in data.items()},references=reference_files(config),
                            code={n:sha256(PROJECT/n) for n in CODE})
            pin_identity(folder/'experiment.json',identity)
            reference_metadata = read_json_snapshot(root/'dev'/'experiments'/config['reference_experiment']/'experiment.json')
            if reference_metadata['signatures'] != identity['signatures']:
                raise ValueError('Reference four-model experiment used different Dev data')
            samples = fixed_validation_samples(source['val'],config['artifact_examples'])
            cohort = dict(experiment_id=experiment_id,signatures=identity['signatures'],settings=identity['settings'])
            reports = []
            estimates = {r['model']:r['estimated_train_5_epochs_seconds']+r['estimated_val_5_epochs_seconds'] for r in pilot['reports']}
            checked_epochs = {}
            def progress(name,done,speed):
                epoch = (done-1)//len(data['train'])
                if checked_epochs.get(name) != epoch:
                    if sha256(config['chunks'][0]['manifest']) != identity['manifest_sha256'] or sha256(config['artifact_examples']) != identity['examples_sha256']:
                        raise ValueError('Pinned Dev manifest/fixed examples changed during training')
                    ensure_files({str(PROJECT/n):h for n,h in identity['code'].items()})
                    checked_epochs[name] = epoch
                future = sum(estimates[n] for n in MODEL_ORDER[MODEL_ORDER.index(name)+1:])
                runtime_path = folder/name/'runtime.json'
                runtime = read_json_snapshot(runtime_path) if runtime_path.exists() else dict(phases={})
                completed_epochs = done//len(data['train'])
                if completed_epochs:
                    phases = runtime['phases']
                    estimates[name] = 5*sum(phases.get(k,0) for k in ('training','validation','checkpoint','export'))/completed_epochs
                remaining = (5*len(data['train'])-done)/speed if speed else estimates[name]
                reference = next(r for r in pilot['reports'] if r['model']==name)
                remaining += max(0,5-completed_epochs)*reference['estimated_val_5_epochs_seconds']/5
                parent.update(total=10*len(data['train']),completed=len(reports)*5*len(data['train'])+done,unit='frames',
                              phase='training',model=name,queue_eta_seconds=remaining+future,
                              eta_source='Current measured speed + pilot/epoch forecasts; postprocessing additional')
            for name in MODEL_ORDER:
                check_stop(parent)
                initial = pin_initial_weights(folder/name,name)
                directory = parent.directory/experiment_id/name
                with Monitor(directory,'dev_training_model',model=name,chunk='Dev: new architecture LR=.0003') as child,stage_logs(directory):
                    own = child.stopping; child.stopping = lambda: parent.stopping() or own()
                    report = train_trial_model(config,data,samples,folder/name,name,child,cohort,progress)
                if report['initial_state_sha256'] != initial:
                    raise ValueError('Training did not start from the pinned fresh weights')
                reports.append(report)
                atomic_json_save(dict(complete=False,experiment_id=experiment_id,reports=reports),folder/'report.json')
            compare_histories(folder,cohort,pattern='*/artifacts/curves.json')
            check_stop(parent)
            directory = parent.directory/experiment_id/'cpu_audit'
            with Monitor(directory,'dev_diagnostic_task',phase='CPU checkpoint/history audit') as child,stage_logs(directory):
                audit = cpu_audit(folder,reports,identity['signatures'],train_length=len(data['train']))
                atomic_json_save(audit,folder/'audit.json')
                child.update(completed=2,total=2,unit='models')
            checkpoints = {str(folder/r['model']/f'{kind}_checkpoint.pt'):h
                           for r in audit['findings'] for kind,h in r['checkpoint_hashes'].items()}
            per_string = {}
            for row in reports:
                for kind in ('best','last'):
                    check_stop(parent)
                    directory = parent.directory/experiment_id/(row['model']+'_'+kind+'_val')
                    with Monitor(directory,'dev_diagnostic_task',model=row['model'],phase='Dev Val '+kind) as child,stage_logs(directory):
                        own = child.stopping;child.stopping = lambda: parent.stopping() or own()
                        model,state = checkpoint_model(folder/row['model']/f'{kind}_checkpoint.pt',row['model'],identity['signatures'],kind=='last')
                        per_string[row['model']+'_'+kind] = evaluate_strings(model,data['val'],config['device'],child,state['history'][-1]['validation'])
                        atomic_json_save(per_string,folder/'per_string.json')
                        model.cpu(); del model,state
                        if config['device']=='cuda':
                            torch.cuda.empty_cache()
            for d in data.values():
                d.assert_unchanged();d.close()
            ensure_files(identity['references'])
            ensure_files(checkpoints)
            check_stop(parent)
            from architecture_external import evaluate_guitarset
            external = evaluate_guitarset(config,folder,reports,identity['signatures'],parent)
            ensure_files(checkpoints)
            ensure_files(identity['references'])
            if sha256(config['chunks'][0]['manifest']) != identity['manifest_sha256'] or sha256(config['artifact_examples']) != identity['examples_sha256']:
                raise ValueError('Pinned Dev manifest/fixed examples changed')
            ensure_files({str(PROJECT/n):h for n,h in identity['code'].items()})
            for d in data.values():
                d.assert_unchanged()
            final = dict(complete=False,experiment_id=experiment_id,reports=reports,per_string=per_string,
                         guitarset_evaluation=str(external),test_used=False,full_training=False,other_seeds=False)
            atomic_json_save(final,folder/'report.json')
            check_stop(parent)
            parent.update(phase='CPU comparison report',queue_eta_seconds=None)
            from architecture_training_report import export_comparison
            directory = parent.directory/experiment_id/'report'
            with Monitor(directory,'report',chunk='Six architectures') as child,stage_logs(directory):
                export_comparison(folder,config,final)
                child.update(completed=1,total=1,last_success=str(folder/'REPORT.pdf'))
            final['complete'] = True
            atomic_json_save(final,folder/'report.json')
            project_event(f'Architecture training {experiment_id} complete: two fresh models x five epochs, CPU audit, Dev Val and GuitarSet, report. PDF visual review pending; no SynthTab Test or further training.')
            parent.update(completed=10*len(data['train']),total=10*len(data['train']),queue_eta_seconds=0,
                          phase='completed',last_success=str(folder/'REPORT.pdf'))
        finally:
            for d in data.values():
                d.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(PROJECT/'dev_architecture_training_config.json'))
    parser.add_argument('--experiment-id',required=True)
    parser.add_argument('--stop',action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    directory = Path(config['root'])/'monitors'/'dev_architecture_train'/'all'
    directory.mkdir(parents=True,exist_ok=True)
    if args.stop:
        (directory/'stop.request').touch()
        return
    if (directory/'status.json').exists():
        status = read_json_snapshot(directory/'status.json')
        if status['state'] in ('running','waiting') and alive(status['pid']):
            raise ValueError('Architecture training queue already running')
    with Monitor(directory,'dev_architecture_train') as parent,stage_logs(directory):
        train_queue(config,parent,args.experiment_id)


if __name__ == '__main__':
    main()
