"""Registered 30-GPU-hour real-audio queue; old runners/results remain separate."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
import models
from audio_utils import AudioConfig,atomic_json_save,atomic_torch_save,file_identity
from dataset import GuitarDataset,datasets_from_manifest,feature_cache_path
from dev_architecture_train import keep_awake,ensure_files
from dev_architecture_pilot import acceptance_tests
from dev_diagnostics import checkpoint_model
from dev_training import reconcile_steps,project_event
from experiment_runner import seed_all,stage_logs
from guitarset_evaluation import evaluate_variant,export_examples,verified_sources,fixed_examples
from packed_dataset import prepare_packed,PackedDataset,sha256,source_identities
from process_monitor import Monitor,read_json_snapshot,require_space,alive
from profile_workflow import memory_sample,tensor_digest
from train_utils import train_model
from training_artifacts import EpochArtifacts,compare_histories,plt
from workflow_lock import waiting_workflow_lease
from weekly_protocol import MODELS,POLICY,PerformerDataset,GPUBudget,build_folds,fingerprint,performer_summary

PROJECT=Path(__file__).parent
TASKS=('weekly_real_audio','dev_final_evaluate','guitarset_transfer_complete','guitarset_cv_pilot','guitarset_cv_train')

def pin(path,value):
    if path.exists() and read_json_snapshot(path)!=value:raise ValueError('Pinned identity changed: '+str(path))
    atomic_json_save(value,path)

class Queue:
    def __init__(self,config,parent,attempt):
        if config.get('gpu_limit_hours')!=30 or config.get('reserve_gib')!=100 or config.get('protocol')!=POLICY:
            raise ValueError('Approved weekly settings require30h,100GiB reserve and performer protocol')
        self.config=config;self.parent=parent;self.root=Path(config['root'])
        if Path(attempt).name!=attempt or not attempt.startswith('real_audio_'):raise ValueError('Invalid weekly ID')
        self.attempt=attempt;self.folder=self.root/'weekly'/attempt;self.folder.mkdir(parents=True,exist_ok=True)
        self.budget=GPUBudget(self.folder/'gpu_budget.json');self.identity=None
    def stop(self):
        require_space(self.root,reserve_gib=100)
        if self.budget.error:raise self.budget.error
        return self.parent.stopping() or self.budget.expired()
    def check(self):
        if self.stop():raise InterruptedError('Weekly queue stopped or 30h budget exhausted; committed work retained')
    @contextmanager
    def task(self,name,*,gpu=False,**fields):
        self.check();directory=self.parent.directory/self.attempt/name
        with Monitor(directory,'weekly_task',chunk=name,**fields) as monitor,stage_logs(directory):
            own=monitor.stopping;monitor.stopping=lambda:own() or self.stop()
            if gpu:
                with self.budget.measure():yield monitor
            else:yield monitor
        self.check()
    def guard(self):
        ensure_files(self.identity['code']);ensure_files(self.identity['checkpoints'])
        ensure_files(self.identity['source_manifests'])
    def variants(self):
        audit=self.root/'reports/matched_seeds_20261018'
        if not read_json_snapshot(audit/'audit.json')['complete']:raise ValueError('Matched Dev audit required')
        cohort=read_json_snapshot(audit/'comparison.json');rows=cohort['runs']
        if len(rows)!=18 or {(r['seed'],r['model']) for r in rows}!={(s,n) for s in (42,43,44) for n in MODELS}:
            raise ValueError('Matched 18-model cohort required')
        signatures=read_json_snapshot(self.root/'dev/experiments/dev_seeds43_44_20261016/experiment.json')['signatures']
        variants=[]
        for r in sorted(rows,key=lambda r:(MODELS.index(r['model']),r['seed'])):
            path=Path(r['folder'])/'best_checkpoint.pt';expected=cohort['sources'][str(path)]
            if sha256(path)!=expected:raise ValueError('Audited frozen best changed')
            model,state=checkpoint_model(path,r['model'],signatures)
            if state['training_config']['seed']!=r['seed'] or state['history'][-1]['validation']!=r['best']:
                raise ValueError('Best checkpoint selection changed')
            variants.append(dict(id=f"{r['model']}_seed{r['seed']}",model=r['model'],seed=r['seed'],
                                 checkpoint=str(path),sha256=expected,signatures=signatures,
                                 epoch=r['best_epoch'],dev_f1=r['best']['active_f1']))
            del model,state
        return variants
    def initialize(self):
        with self.task('source_registration') as m:
            variants=self.variants()
            self.dev_manifest=self.root/'dev/prepared/manifest.json'
            self.gs_manifest=self.root/'guitarset/prepared_precision_v2/manifest.json'
            gs=read_json_snapshot(self.gs_manifest)
            if not gs['complete'] or len(gs['records'])!=357 or gs['total_frames']!=680553 or len(gs['rejected'])!=3:
                raise ValueError('Approved GuitarSet coverage changed')
            self.identity=dict(config=self.config,attempt=self.attempt,settings=dict(lr=.0003,weight_decay=0,batch=256,
                precision='FP32',epochs=5,seed=42,context=1,silence_weight=.1,policy=POLICY,gpu_limit_hours=30),
                variants=variants,checkpoints={v['checkpoint']:v['sha256'] for v in variants},
                source_manifests={str(p):sha256(p) for p in (self.dev_manifest,self.gs_manifest)},
                code={str(p):sha256(p) for p in sorted(PROJECT.glob('*.py'))})
            pin(self.folder/'identity.json',self.identity)
            # Final Test is globally registered once, BEFORE loading its dataset or making predictions.
            registration=self.root/'dev/final_evaluations/registered.json'
            registration.parent.mkdir(parents=True,exist_ok=True)
            pin(registration,dict(weekly_identity=fingerprint(self.identity),attempt=self.attempt,
                                  variants=variants,manifest_sha256=sha256(self.dev_manifest),
                                  criterion='six architectures, three seeds; frozen Dev-best, no tuning after Test'))
            m.update(completed=1,total=1)
    def evaluation(self,data,records,variants,folder,stage):
        folder.mkdir(parents=True,exist_ok=True)
        with self.task(stage+'_sources') as m:
            sources=source_identities(data);hashes={str(p):sha256(p) for row in sources for p in
                 (row['audio']['path'],row['annotation']['path'],row['labels']['path'],row['features']['path'])}
            pin(folder/'identity.json',dict(weekly=fingerprint(self.identity),sources=hashes,variants=variants))
            m.update(completed=len(records),total=len(records))
        groups=sorted({r['composition_id'] for r in records})
        draws=np.random.default_rng(42).integers(0,len(groups),size=(1000,len(groups)))
        results=[]
        fixed=fixed_examples(data,records) if stage=='guitarset_transfer' else self.generic_examples(data,records)
        atomic_json_save(fixed,folder/'fixed_examples.json')
        for i,v in enumerate(variants):
            self.guard();self.check()
            ensure_files({v['checkpoint']:v['sha256']})
            with self.task(stage+'/'+v['id'],gpu=True,model=v['model']) as m:
                seed_all(v['seed']);model,state=checkpoint_model(v['checkpoint'],v['model'],v['signatures'])
                token=fingerprint(dict(weekly=fingerprint(self.identity),stage=stage,variant=v,sources=hashes))
                result=evaluate_variant(model,data,records,folder/v['id'],token,m,groups,draws,
                                        parent_update=lambda done:self.parent.update(phase=stage,model=v['model'],
                                            completed=i*len(data)+done,total=len(variants)*len(data),unit='frames'))
                export_examples(model,data,records,fixed,result,folder/v['id']/'examples',token,m,'cuda')
                model.cpu();del model,state;torch.cuda.empty_cache()
                if sha256(v['checkpoint'])!=v['sha256']:raise ValueError('Inference changed checkpoint')
            results.append(dict(variant=v,metrics=result))
            atomic_json_save(dict(complete=False,variants=results),folder/'report.json')
        ensure_files(hashes);self.guard()
        report=dict(complete=True,variants=results,frames=len(data),tracks=len(records),training=False,stage=stage)
        atomic_json_save(report,folder/'report.json');self.report_stage(folder,report)
        return report
    def generic_examples(self,data,records):
        examples=[]
        for track,r in enumerate(records):
            _,labels=data._load_track(track)
            active=((labels!=25).any(1)).nonzero().flatten()
            active=active[active>=63]
            if len(active):examples.append(dict(track=track,frame=int(active[0])))
            if len(examples)==3:break
        return examples
    def dev_final(self):
        # Only the approved final stage requests Test. No training/pilot can call this loader.
        with self.task('dev_test_prepare') as m:
            data=datasets_from_manifest(self.dev_manifest,splits=('test',),context_frames=1,lru_size=64,
                                       lru_bytes=2**31,reuse_validation=True)['test']
            records=[]
            for i,r in enumerate(data.records):
                self.check();f,y=data._load_track(i)
                records.append(dict(audio_path=r.audio_path,labels_path=r.labels_path,group_id=r.group_id,
                                    frames=len(y),composition_id=r.group_id,performer_id='synthtab',performance_style='synthetic'))
                m.update(completed=i+1,total=len(data.records),unit='tracks')
            # An additional lossless final cache; original cache remains intact.
            prepare_packed(data,self.folder/'dev_test_packed',m,reserve_gib=100)
        try:return self.evaluation(data,records,self.identity['variants'],self.folder/'dev_final_evaluate','dev_final_test')
        finally:data._lru.clear()
    def guitarset(self):
        manifest=read_json_snapshot(self.gs_manifest);records=manifest['records']
        with self.task('guitarset_sources_and_packing') as m:
            hashes=verified_sources(self.root,manifest,m)
            pin(self.folder/'guitarset_source_hashes.json',hashes)
            data=GuitarDataset([dict(audio_path=r['audio_path'],labels_path=r['labels_path'],group_id=r['group_id']) for r in records],
                              manifest['cache_dir'],context_frames=1,split=None,lru_size=64,lru_bytes=2**31,reuse_validation=True)
            for i,r in enumerate(records):
                self.check();_,y=data._load_track(i)
                if len(y)!=r['frames']:raise ValueError('GuitarSet frames changed')
            path=prepare_packed(data,self.folder/'guitarset_packed',m,reserve_gib=100)
        return data,PackedDataset(data,path),records
    def duplicates(self,records):
        path=self.folder/'duplicates.json'
        with self.task('guitarset_duplicate_audit') as m:
            identities={r['audio_path']:file_identity(r['audio_path']) for r in records}
            if path.exists():
                receipt=read_json_snapshot(path)
                if receipt['identities']!=identities:raise ValueError('Duplicate audit sources changed')
                return receipt['components']
            by_hash={};components=[]
            for i,r in enumerate(records):
                self.check();h=hashlib.sha256()
                with sf.SoundFile(r['audio_path']) as stream:
                    h.update(f'{stream.samplerate}:{stream.channels}:{stream.frames}'.encode())
                    for block in stream.blocks(blocksize=65536,dtype='float32',always_2d=True):
                        self.check();h.update(block.tobytes())
                components.append(h.hexdigest());by_hash.setdefault(h.hexdigest(),[]).append(i)
                m.update(completed=i+1,total=len(records),unit='tracks')
            atomic_json_save(dict(identities=identities,components=components,
                                 duplicate_groups=[v for v in by_hash.values() if len(v)>1]),path)
            return components
    def views(self,packed,records,protocol,fold,*,pilot=False):
        return {split:PerformerDataset(packed,records,protocol,fold,split,
                     limit_frames=(32768 if split=='train' else 8192) if pilot else None) for split in ('train','val')}
    def samples(self,data,packed,records,protocol,fold):
        out=[]
        for track in protocol['folds'][fold]['parts']['val']:
            f,y=data._load_track(track);active=((y!=25).any(1)).nonzero().flatten()
            if len(active):
                frame=int(active[len(active)//2]);r=records[track]
                out.append((f[frame:frame+1].clone(),dict(split='val',audio_path=r['audio_path'],
                           group_id=r['group_id'],frame=frame,performer_id=r['performer_id'])))
            if len(out)==3:break
        pin(self.folder/f'fold{fold:02d}_validation_examples.json',[meta for _,meta in out])
        return out
    def train(self,name,data,examples,folder,m,*,pilot=False,stop_first=False):
        folder.mkdir(parents=True,exist_ok=True);seed_all(42)
        model=getattr(models,name)();initial=tensor_digest(model.state_dict())
        pin(folder/'initialization.json',dict(model=name,initial=initial,seed=42,pilot=pilot,
                                             train=data['train'].checkpoint_signature,val=data['val'].checkpoint_signature))
        if not (folder/'initial_weights.pt').exists():atomic_torch_save(model.state_dict(),folder/'initial_weights.pt')
        elif tensor_digest(torch.load(folder/'initial_weights.pt',weights_only=True,map_location='cpu'))!=initial:
            raise ValueError('Fresh weights changed')
        model.cuda();torch.cuda.reset_peak_memory_stats();optimizer=torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=0)
        last=folder/'last_checkpoint.pt'
        saved=torch.load(last,weights_only=True,map_location='cpu') if last.exists() else None
        if not saved and (folder/'runtime.json').exists():raise ValueError('Training lost committed checkpoint')
        steps=folder/'step_loss.jsonl';reconcile_steps(steps,saved or dict(global_step=0))
        runtime=read_json_snapshot(folder/'runtime.json') if (folder/'runtime.json').exists() else dict(phases={},peak_ram=0,peak_vram=0)
        artifacts=EpochArtifacts(folder/'artifacts',model,f'{name} | GuitarSet {folder.parent.name}',samples=examples,
                                 history=saved['history'] if saved else (),cohort=dict(week=self.attempt,fold=folder.parent.name,pilot=pilot))
        if not saved:artifacts.activations(0)
        active={};phases=runtime['phases'];calls=[0]
        def should_stop():
            calls[0]+=1
            return m.stopping() or stop_first
        def persist():atomic_json_save(runtime,folder/'runtime.json')
        def phase(key,event):
            torch.cuda.synchronize()
            if event=='start':
                self.guard();active[key]=time.perf_counter();m.update(phase=key)
            else:
                elapsed=time.perf_counter()-active.pop(key);phases[key]=phases.get(key,0)+elapsed
                if key=='checkpoint' and 'training' in active:active['training']+=elapsed
        def committed(path,step):m.update(checkpoint=path,last_checkpoint_at=time.time());persist();m.event('checkpoint',step=step,path=path)
        def batch(epoch,index,step,loss):
            with steps.open('a',encoding='utf-8') as stream:stream.write(json.dumps(dict(step=step,epoch=epoch+1,batch=index+1,loss=loss))+'\n')
            memory=memory_sample()
            if memory['ram_bytes']>6*2**30:raise MemoryError('Training exceeds 6 GiB')
            runtime['peak_ram']=max(runtime['peak_ram'],memory['ram_bytes']);runtime['peak_vram']=max(runtime['peak_vram'],memory['gpu_peak_bytes'])
            done=epoch*len(data['train'])+min((index+1)*256,len(data['train']))
            m.update(completed=done,total=(1 if pilot else 5)*len(data['train']),unit='frames',epoch=epoch+1,
                     batch=index+1,total_batches=math.ceil(len(data['train'])/256),loss=loss,ram_bytes=memory['ram_bytes'],
                     gpu_memory_bytes=memory['gpu_peak_bytes'],free_gpu_bytes=memory['gpu_free_bytes'])
            self.parent.update(phase='GuitarSet pilot' if pilot else 'GuitarSet training',model=name,fold=folder.parent.name,
                               current_frames=done,current_total=(1 if pilot else 5)*len(data['train']),gpu_hours_used=self.budget.used/3600)
            require_space(self.root,reserve_gib=100)
        def export(item):
            began=time.perf_counter();artifacts(item)
            compare_histories(folder.parent,artifacts.cohort,pattern='*/artifacts/curves.json')
            lines=[json.loads(line) for line in steps.read_text(encoding='utf-8').splitlines()]
            fig,ax=plt.subplots(figsize=(8,3.2),layout='constrained');ax.plot([r['step'] for r in lines],[r['loss'] for r in lines],linewidth=.6)
            ax.set(xlabel='Optimizer step',ylabel='Batch loss');fig.savefig(folder/'artifacts/step_loss.png',dpi=150);plt.close(fig)
            phases['export']=phases.get('export',0)+time.perf_counter()-began;persist()
            m.update(validation=item['validation']);m.event('epoch',**item)
            project_event(f'Weekly {self.attempt}: {folder.parent.name} {name} epoch{item["epoch"]+1}, Val F1={item["validation"]["active_f1"]:.4f}.')
        if saved and saved['epoch'] and saved['next_batch']==0:
            model.load_state_dict(saved['model_state_dict'])
            if not (folder/'artifacts/curves.json').exists() or read_json_snapshot(folder/'artifacts/curves.json')['history']!=saved['history']:
                export(saved['history'][-1])
        epochs=1 if pilot else 5
        try:
            history=train_model(model,optimizer,data['train'],data['val'],num_epochs=epochs,batch_size=256,device='cuda',seed=42,
                silence_weight=.1,checkpoint_dir=folder,checkpoint_every_steps=1 if stop_first else 1000,checkpoint_every_seconds=300,
                should_stop=should_stop,on_batch=batch,on_epoch=export,on_checkpoint=committed,on_phase=phase,
                on_validation=lambda done,total:m.update(validation_completed=done,validation_total=total),split_policy=POLICY)
        finally:persist();model.cpu();del model,optimizer;torch.cuda.empty_cache()
        if stop_first:
            state=torch.load(last,weights_only=True,map_location='cpu')
            if not state['global_step']:raise ValueError('Pilot did not save an optimizer step')
            return None
        if len(history)!=epochs:raise InterruptedError('Training stopped; committed checkpoint retained')
        result=self.audit_training(folder,data,name,epochs)
        result.update(runtime=runtime,model=name);atomic_json_save(result,folder/'result.json');return result
    def audit_training(self,folder,data,name,epochs):
        states={};signatures={s:d.checkpoint_signature for s,d in data.items()}
        for kind in ('best','last'):
            path=folder/f'{kind}_checkpoint.pt';model,state=checkpoint_model(path,name,signatures,last=kind=='last' and epochs==5)
            c=state['training_config']
            if (c.get('split_policy')!=POLICY or c['seed']!=42 or c['batch_size']!=256 or
                    state['global_step']!=state['epoch']*math.ceil(len(data['train'])/256) or not state['optimizer_state_dict']['state']):
                raise ValueError('Training audit failed')
            for g in state['optimizer_state_dict']['param_groups']:
                if g['lr']!=.0003 or g['weight_decay']!=0:raise ValueError('Optimizer settings changed')
            for values in state['optimizer_state_dict']['state'].values():
                if any(isinstance(t,torch.Tensor) and not torch.isfinite(t).all() for t in values.values()):raise ValueError('Nonfinite Adam')
            states[kind]=state;del model
        a,b=states['last'],states['best']
        if a['epoch']!=epochs or a['next_batch']!=0 or len(a['history'])!=epochs or b['history']!=a['history'][:b['epoch']]:raise ValueError('Budget audit failed')
        if b['history'][-1]['validation']['active_f1']!=max(h['validation']['active_f1'] for h in a['history']):raise ValueError('Best selection failed')
        if read_json_snapshot(folder/'artifacts/curves.json')['history']!=a['history']:raise ValueError('Plot/history mismatch')
        return dict(complete=True,history=a['history'],last_step=a['global_step'],best_epoch=b['epoch'],
                    best=b['history'][-1]['validation'],last=a['history'][-1]['validation'],
                    signatures=signatures,checkpoint=str(folder/'best_checkpoint.pt'),
                    best_sha256=sha256(folder/'best_checkpoint.pt'),last_sha256=sha256(folder/'last_checkpoint.pt'))
    def pilots(self,data,packed,records,protocol):
        folder=self.folder/'guitarset_cv_pilot';folder.mkdir(exist_ok=True);reports=[]
        views=self.views(packed,records,protocol,0,pilot=True);examples=self.samples(data,packed,records,protocol,0)
        for name in MODELS:
            target=folder/'fold00'/name
            with self.task('pilot/'+name,gpu=True,model=name) as m:
                marker=target/'stop_resume_verified.json'
                if not marker.exists():
                    if not (target/'last_checkpoint.pt').exists():self.train(name,views,examples,target,m,pilot=True,stop_first=True)
                    self.check();report=self.train(name,views,examples,target,m,pilot=True)
                    before=sha256(target/'last_checkpoint.pt');self.train(name,views,examples,target,m,pilot=True)
                    if sha256(target/'last_checkpoint.pt')!=before:raise ValueError('Completed pilot retrained')
                    atomic_json_save(dict(complete=True,checkpoint=before),marker)
                else:
                    if sha256(target/'last_checkpoint.pt')!=read_json_snapshot(marker)['checkpoint']:raise ValueError('Pilot changed')
                    report=read_json_snapshot(target/'result.json')
                reports.append(report)
        estimated=0
        for r in reports:
            phases=r['runtime']['phases']
            for fold in range(6):
                counts={s:sum(records[i]['frames'] for i in protocol['folds'][fold]['parts'][s]) for s in ('train','val')}
                estimated+=5*(counts['train']/len(views['train'])*phases.get('training',0)+
                              counts['val']/len(views['val'])*phases.get('validation',0)+phases.get('export',0))
        # Add conservative30% overhead and final fold inference before applying the3h reserve.
        forecast=estimated*1.3+3600
        result=dict(complete=True,reports=reports,forecast_seconds=forecast,used_gpu_seconds=self.budget.used,
                    fits_budget=self.budget.used+forecast<=27*3600)
        atomic_json_save(result,folder/'report.json');self.report_stage(folder,result)
        return result
    def cv_train(self,data,packed,records,protocol,pilot):
        folder=self.folder/'guitarset_cv_train';folder.mkdir(exist_ok=True);reports=[]
        admission=folder/'admission.json'
        if not admission.exists():
            if not pilot['fits_budget']:raise InterruptedError('Forecast exceeds27h including3h reserve; no main training started')
            atomic_json_save(dict(approved_forecast=pilot['forecast_seconds'],used_at_admission=self.budget.used,
                                 weekly=fingerprint(self.identity),protocol=fingerprint(protocol)),admission)
        elif read_json_snapshot(admission)['weekly']!=fingerprint(self.identity):raise ValueError('CV admission changed')
        for fold in range(6):
            views=self.views(packed,records,protocol,fold);examples=self.samples(data,packed,records,protocol,fold)
            for name in MODELS:
                target=folder/f'fold{fold:02d}'/name;self.guard()
                with self.task(f'train/fold{fold:02d}/'+name,gpu=True,model=name) as m:
                    if (target/'result.json').exists():
                        report=read_json_snapshot(target/'result.json')
                        if sha256(target/'best_checkpoint.pt')!=report['best_sha256'] or sha256(target/'last_checkpoint.pt')!=report['last_sha256']:
                            raise ValueError('Completed CV checkpoint changed')
                        self.audit_training(target,views,name,5)
                    else:report=self.train(name,views,examples,target,m)
                    reports.append(dict(report,fold=fold))
                    self.parent.update(completed=len(reports),total=36,unit='models',phase='GuitarSet training')
                    atomic_json_save(dict(complete=False,reports=reports),folder/'report.json')
        # Freeze ALL36 best checkpoint before opening ANY outer-fold Test dataset.
        frozen={r['checkpoint']:r['best_sha256'] for r in reports};pin(folder/'frozen_outer_checkpoints.json',frozen)
        evaluations=[]
        for fold in range(6):
            ids=protocol['folds'][fold]['parts']['test'];selected=[records[i] for i in ids]
            test=GuitarDataset([dict(audio_path=r['audio_path'],labels_path=r['labels_path'],group_id=r['group_id']) for r in selected],
                               data.cache_dir,context_frames=1,split=None,lru_size=64,lru_bytes=2**31,reuse_validation=True)
            try:
                variants=[dict(id=r['model'],model=r['model'],checkpoint=r['checkpoint'],sha256=r['best_sha256'],
                               signatures=r['signatures'],seed=42,epoch=r['best_epoch']) for r in reports if r['fold']==fold]
                outcome=self.evaluation(test,selected,variants,folder/f'fold{fold:02d}/outer_test',f'outer_fold{fold:02d}')
                evaluations.append(dict(fold=fold,report=outcome))
            finally:test._lru.clear()
        scores={name:[next(v['metrics']['aggregate']['active_f1'] for v in e['report']['variants'] if v['variant']['model']==name) for e in evaluations] for name in MODELS}
        summary=performer_summary(scores)
        # Also retain true pooled counts; macro performer F1 remains primary.
        for name in MODELS:
            values=[next(v['metrics'] for v in e['report']['variants'] if v['variant']['model']==name) for e in evaluations]
            from dev_diagnostics import confusion_metrics
            summary['models'][name]['pooled']=confusion_metrics(sum((torch.tensor(v['confusion']) for v in values),torch.zeros(6,26,26,dtype=torch.long)))
        ensure_files(frozen)
        result=dict(complete=True,reports=reports,evaluations=evaluations,summary=summary,
                    primary='macro_performer_active_f1',composition_disjoint=False,seeds=[42])
        atomic_json_save(result,folder/'report.json');self.report_stage(folder,result);return result
    def report_stage(self,folder,result):
        from weekly_reporting import stage_report
        with self.task('report/'+folder.name) as m:
            stage_report(folder,result,self.budget.used);m.update(completed=1,total=1,last_success=str(folder/'REPORT.pdf'))
    def run(self,command):
        with waiting_workflow_lease(self.root,'weekly_real_audio',self.parent),keep_awake():
            with self.budget.measure():acceptance_tests(self.folder,self.parent)
            self.initialize();self.guard()
            if command in ('weekly_real_audio','dev_final_evaluate'):self.dev_final()
            if command=='dev_final_evaluate':return
            data,packed,records=self.guitarset()
            try:
                if command in ('weekly_real_audio','guitarset_transfer_complete'):
                    variants=[v for v in self.identity['variants'] if v['seed'] in (43,44)]
                    transfer=self.evaluation(data,records,variants,self.folder/'guitarset_transfer_complete','guitarset_transfer')
                    # Existing six seed42 measurements are referenced, never recomputed or overwritten.
                    old=read_json_snapshot(self.root/'dev/experiments/dev_architectures_lr0003_seed42_20261015/comparison.json')
                    atomic_json_save(dict(seed42=old['external'],seed43_44=transfer,complete=True),self.folder/'transfer_all_seeds.json')
                if command=='guitarset_transfer_complete':return
                duplicates=self.duplicates(records);protocol=build_folds(records,duplicates);pin(self.folder/'performer_protocol.json',protocol)
                pilot=self.pilots(data,packed,records,protocol)
                if command=='guitarset_cv_pilot':return
                result=self.cv_train(data,packed,records,protocol,pilot)
                ensure_files(read_json_snapshot(self.folder/'guitarset_source_hashes.json'));self.guard()
                final=dict(complete=True,attempt=self.attempt,gpu_seconds=self.budget.used,
                           stages=['dev_final_evaluate','guitarset_transfer_complete','guitarset_cv_pilot','guitarset_cv_train'],
                           primary=result['summary'],no_further_training=True)
                atomic_json_save(final,self.folder/'report.json');self.report_stage(self.folder,final)
                project_event(f'Weekly queue {self.attempt} complete; final PDF visual review pending. No next training.')
            finally:packed.close();data._lru.clear()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=TASKS)
    p.add_argument('--config',default=str(PROJECT/'weekly_real_audio_config.json'));p.add_argument('--experiment-id',required=True)
    p.add_argument('--stop',action='store_true');args=p.parse_args();config=read_json_snapshot(args.config)
    directory=Path(config['root'])/'monitors/weekly_real_audio/all';directory.mkdir(parents=True,exist_ok=True)
    if args.stop:(directory/'stop.request').touch();return
    if (directory/'status.json').exists():
        old=read_json_snapshot(directory/'status.json')
        if old['state'] in ('running','waiting') and alive(old['pid']):raise ValueError('Weekly queue already running')
    with Monitor(directory,'weekly_real_audio') as parent,stage_logs(directory):
        Queue(config,parent,args.experiment_id).run(args.command)

if __name__=='__main__':main()
