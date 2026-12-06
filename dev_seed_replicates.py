"""Pre-registered, sequential six-architecture Dev seed replication; no Test."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch
import models
from audio_utils import atomic_json_save, atomic_torch_save
from dev_architecture_train import keep_awake, ensure_files, check_stop
from dev_architecture_pilot import acceptance_tests
from dev_training import reconcile_steps, project_event
from experiment_runner import chunk_datasets, load_config, seed_all, stage_logs
from packed_dataset import PackedDataset, sha256, source_identities
from process_monitor import Monitor, read_json_snapshot, require_space, alive
from profile_workflow import memory_sample, tensor_digest
from train_utils import train_model
from training_artifacts import EpochArtifacts, fixed_validation_samples, compare_histories
from workflow_lock import waiting_workflow_lease

PROJECT = Path(__file__).parent
ORDER = ('TabCNNBaseline','FullFrequencyUNet','TruncatedFrequencyUNet',
         'AdditiveFrequencyEncoder','FrequencyUNetPlusPlus','FrequencyLinkNet')
SEEDS = (43,44)


def run_model(config, data, samples, folder, name, seed, monitor, progress=lambda *a: None):
    """Keep core training/checkpoint semantics; only independent RNG seed changes."""
    folder = Path(folder);folder.mkdir(parents=True,exist_ok=True)
    seed_all(seed)
    model = getattr(models,name)()
    initial = tensor_digest(model.state_dict())
    info = dict(seed=seed,model=repr(model),initial_state_sha256=initial,lr=.0003,weight_decay=0)
    path = folder/'initialization.json'
    if path.exists() and read_json_snapshot(path) != info:
        raise ValueError('Initial weights/settings changed')
    atomic_json_save(info,path)
    weights = folder/'initial_weights.pt'
    if weights.exists():
        if tensor_digest(torch.load(weights,weights_only=True,map_location='cpu')) != initial:
            raise ValueError('Initial weight snapshot changed')
    else:
        atomic_torch_save(model.state_dict(),weights)
    device = config['device']
    if device == 'cuda':
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=0.)
    checkpoint = folder/'last_checkpoint.pt'
    if (folder/'result.json').exists():
        prior = read_json_snapshot(folder/'result.json')
        if (sha256(checkpoint)!=prior['checkpoint_sha256'] or
                sha256(folder/'best_checkpoint.pt')!=prior['best_checkpoint_sha256']):
            raise ValueError('Completed replicate checkpoint changed')
    saved = torch.load(checkpoint,weights_only=True,map_location='cpu') if checkpoint.exists() else None
    runtime_path = folder/'runtime.json'
    if not saved and runtime_path.exists():
        raise ValueError('Committed replicate lost checkpoint')
    steps = folder/'step_loss.jsonl';reconcile_steps(steps,saved or dict(global_step=0))
    runtime = read_json_snapshot(runtime_path) if runtime_path.exists() else dict(phases={},peak_ram_bytes=0,peak_gpu_bytes=0)
    phases = runtime['phases'];active = {}
    cohort = f'Dev LR=.0003 WD0 seed{seed} five epochs'
    artifacts = EpochArtifacts(folder/'artifacts',model,f'{name} | seed{seed}',samples=samples,
                               history=saved['history'] if saved else (),cohort=cohort)
    if not saved:
        artifacts.activations(0)
    def snapshot():
        atomic_json_save(runtime,runtime_path)
    def phase(key,event):
        if device == 'cuda':
            torch.cuda.synchronize()
        if event == 'start':
            active[key] = time.perf_counter();monitor.update(phase=key)
        else:
            elapsed = time.perf_counter()-active.pop(key)
            phases[key] = phases.get(key,0)+elapsed
            if key == 'checkpoint' and 'training' in active:
                active['training'] += elapsed
    def committed(path,step):
        snapshot();monitor.update(checkpoint=str(path),last_checkpoint_at=time.time())
        monitor.event('checkpoint',path=str(path),step=step)
    def batch(epoch,index,step,loss):
        require_space(config['root'],reserve_gib=config.get('reserve_gib',100))
        with steps.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(step=step,epoch=epoch+1,batch=index+1,loss=loss))+'\n')
        m = memory_sample()
        if m['ram_bytes'] > 6*2**30:
            raise MemoryError('Replicate exceeds 6 GiB RAM')
        runtime['peak_ram_bytes'] = max(runtime['peak_ram_bytes'],m['ram_bytes'])
        runtime['peak_gpu_bytes'] = max(runtime['peak_gpu_bytes'],m['gpu_peak_bytes'])
        done = epoch*len(data['train'])+min((index+1)*256,len(data['train']))
        elapsed = phases.get('training',0)+time.perf_counter()-active['training']
        speed = done/elapsed if elapsed else 0
        monitor.update(completed=done,total=5*len(data['train']),unit='frames',epoch=epoch+1,
                       batch=index+1,total_batches=math.ceil(len(data['train'])/256),loss=loss,
                       ram_bytes=m['ram_bytes'],gpu_memory_bytes=m['gpu_peak_bytes'],free_gpu_bytes=m['gpu_free_bytes'],
                       epoch_eta_seconds=(len(data['train'])-min((index+1)*256,len(data['train'])))/speed if speed else None)
        progress(done,speed)
    def export(item):
        start = time.perf_counter();artifacts(item)
        compare_histories(folder.parent,cohort,pattern='*/artifacts/curves.json')
        phases['export'] = phases.get('export',0)+time.perf_counter()-start
        snapshot();monitor.update(validation=item['validation'],last_success=f"epoch {item['epoch']+1}/5")
        monitor.event('epoch',**item)
        project_event(f"Seed replication {seed}: {name} epoch {item['epoch']+1}/5, Val F1={item['validation']['active_f1']:.4f}.")
    try:
        history = train_model(model,optimizer,data['train'],data['val'],num_epochs=5,batch_size=256,
            device=device,seed=seed,silence_weight=.1,checkpoint_dir=folder,
            checkpoint_every_steps=1000,checkpoint_every_seconds=300,should_stop=monitor.stopping,
            on_batch=batch,on_epoch=export,on_checkpoint=committed,on_phase=phase,
            on_validation=lambda done,total:monitor.update(validation_completed=done,validation_total=total))
    finally:
        snapshot()
    if len(history) != 5:
        raise InterruptedError('Replicate stopped; committed batch retained')
    # Reuse audit invariants without hardcoding seed42 or a particular architecture.
    last = torch.load(checkpoint,weights_only=True,map_location='cpu')
    best_path = folder/'best_checkpoint.pt';best = torch.load(best_path,weights_only=True,map_location='cpu')
    if (last['epoch'] != 5 or last['next_batch'] != 0 or last['global_step'] != 5*math.ceil(len(data['train'])/256)
            or last['history'] != history or best['history'] != history[:best['epoch']]
            or best['history'][-1]['validation']['active_f1'] != max(h['validation']['active_f1'] for h in history)
            or read_json_snapshot(folder/'artifacts'/'curves.json')['history'] != history):
        raise ValueError('Replicate budget/history/best audit failed')
    for state in (last,best):
        if state['training_config']['seed'] != seed or not state['optimizer_state_dict']['state']:
            raise ValueError('Replicate seed/optimizer audit failed')
        if any(not torch.isfinite(t).all() for t in state['model_state_dict'].values()):
            raise ValueError('Nonfinite checkpoint')
        for values in state['optimizer_state_dict']['state'].values():
            if any(isinstance(t,torch.Tensor) and not torch.isfinite(t).all() for t in values.values()):
                raise ValueError('Nonfinite optimizer')
    result = dict(complete=True,model=name,seed=seed,history=history,best_epoch=best['epoch'],
                  best=best['history'][-1]['validation'],last=history[-1]['validation'],runtime=runtime,
                  checkpoint_sha256=sha256(checkpoint),best_checkpoint_sha256=sha256(best_path),initial_state_sha256=initial)
    atomic_json_save(result,folder/'result.json')
    monitor.update(completed=5*len(data['train']),total=5*len(data['train']),unit='frames')
    return result


def queue(config,parent,attempt):
    if Path(attempt).name != attempt or not attempt.startswith('dev_seeds43_44_'):
        raise ValueError('Path-safe replication attempt required')
    root = Path(config['root']);folder = root/'dev'/'experiments'/attempt;folder.mkdir(parents=True,exist_ok=True)
    reference = root/'dev'/'experiments'/'dev_architectures_lr0003_seed42_20261015'
    with waiting_workflow_lease(root,'dev_seed_replicates',parent),keep_awake():
        acceptance_tests(folder,parent)
        check_stop(parent);require_space(root,reserve_gib=100)
        old = read_json_snapshot(reference/'experiment.json')
        if not read_json_snapshot(reference/'report.json')['complete'] or not read_json_snapshot(reference/'audit.json')['complete']:
            raise ValueError('Completed six-architecture reference required')
        ensure_files({str(PROJECT/n):h for n,h in old['code'].items()})
        ensure_files(old['references'])
        if config != old['config']:
            raise ValueError('Replication must preserve reference settings; seeds are fixed by runner')
        source = chunk_datasets(config['chunks'][0],config,include_test=False)
        data = {}
        try:
            for split in ('train','val'):
                data[split] = PackedDataset(source[split],root/'dev'/'packed'/split/'manifest.json')
                if data[split].checkpoint_signature != old['signatures'][split]:
                    raise ValueError('Dev signature changed')
            if len(data['train'])!=1572472 or len(data['val'])!=200261 or data['train'].group_ids & data['val'].group_ids:
                raise ValueError('Dev coverage/leakage changed')
            sources = {s:source_identities(d) for s,d in source.items()}
            identity = dict(config=config,seeds=list(SEEDS),models=list(ORDER),signatures=old['signatures'],sources=sources,
                            code={str(PROJECT/n):sha256(PROJECT/n) for n in (*old['code'],'dev_seed_replicates.py')},
                            references={str(reference/n):sha256(reference/n) for n in ('report.json','audit.json','experiment.json')},
                            examples_sha256=sha256(config['artifact_examples']),manifest_sha256=sha256(config['chunks'][0]['manifest']))
            target=folder/'experiment.json'
            if target.exists() and read_json_snapshot(target)!=identity:
                raise ValueError('Replicate code/settings/data changed; new attempt required')
            atomic_json_save(identity,target)
            samples=fixed_validation_samples(source['val'],config['artifact_examples'])
            reference_reports = read_json_snapshot(reference/'report.json')['reports']
            reference_reports += read_json_snapshot(root/'dev'/'experiments'/config['reference_experiment']/'report.json')['reports']
            estimates={r['model']:sum(r['runtime']['phases'].values()) for r in reference_reports}
            schedule=[(s,n) for s in SEEDS for n in ORDER]
            reports=[];total=12*5*len(data['train'])
            for seed in SEEDS:
                for name in ORDER:
                    check_stop(parent);ensure_files(identity['code']);ensure_files(identity['references'])
                    if (sha256(config['artifact_examples'])!=identity['examples_sha256'] or
                            sha256(config['chunks'][0]['manifest'])!=identity['manifest_sha256']):
                        raise ValueError('Pinned Dev metadata changed')
                    for d in data.values():d.assert_unchanged()
                    directory=parent.directory/attempt/f'seed{seed}'/name
                    with Monitor(directory,'dev_training_model',model=name,chunk=f'Dev seed{seed} LR=.0003 WD0') as child,stage_logs(directory):
                        own=child.stopping;child.stopping=lambda:parent.stopping() or own()
                        checked=[-1]
                        def progress(done,speed):
                            epoch=(done-1)//len(data['train'])
                            if checked[0]!=epoch:
                                ensure_files(identity['code']);checked[0]=epoch
                            remaining=(5*len(data['train'])-done)/speed if speed else estimates[name]
                            future=sum(estimates[n] for s,n in schedule[len(reports)+1:])
                            parent.update(completed=len(reports)*5*len(data['train'])+done,total=total,unit='frames',
                                          model=name,seed=seed,phase='training',current_model_eta_seconds=remaining,
                                          queue_eta_seconds=remaining+future,
                                          eta_source='Current measured training + seed42 forecasts for unmeasured runs; validation/export additional',
                                          last_success=f'{len(reports)}/12 models complete')
                        report=run_model(config,data,samples,folder/f'seed{seed}'/name,name,seed,child,progress)
                    reports.append(report)
                    atomic_json_save(dict(complete=False,reports=reports,test_used=False),folder/'report.json')
            ensure_files(identity['code']);ensure_files(identity['references'])
            for d in data.values():d.assert_unchanged()
            atomic_json_save(dict(complete=True,reports=reports,test_used=False,guitarset_used=False,
                                 next_action='Analyze matched seeds42/43/44 before any further training'),folder/'report.json')
            parent.update(completed=total,total=total,phase='completed')
            project_event(f'Replication {attempt} complete: six architectures x seeds43/44, five epochs; analysis pending.')
        finally:
            for d in data.values():d.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
    p.add_argument('--experiment-id',required=True);p.add_argument('--stop',action='store_true');a=p.parse_args()
    config=load_config(a.config);directory=Path(config['root'])/'monitors'/'dev_seed_replicates'/'all'
    directory.mkdir(parents=True,exist_ok=True)
    if a.stop:
        (directory/'stop.request').touch();return
    if (directory/'status.json').exists():
        status=read_json_snapshot(directory/'status.json')
        if status['state'] in ('running','waiting') and alive(status['pid']):raise ValueError('Replication already running')
    with Monitor(directory,'dev_seed_replicates') as parent,stage_logs(directory):queue(config,parent,a.experiment_id)


if __name__=='__main__':main()
