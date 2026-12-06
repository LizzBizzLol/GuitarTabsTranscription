"""Finite registered GOAT queue. No settings are selected using model Test scores."""
import argparse
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import subprocess
import time

from audio_utils import atomic_json_save
from dev_architecture_train import keep_awake
from experiment_runner import stage_logs
from process_monitor import Monitor,alive
from workflow_lock import waiting_workflow_lease
from goat_stage.common import CONFIG,digest,fingerprint,pin,read,resource_check
from .task_launcher_graphs import launch,linux_path
from .protocol import select_best,paired_bootstrap

NAMES=('TabCNNBaseline','FullFrequencyUNet','TruncatedFrequencyUNet')
BACKEND='official_reference_graphs'


class Queue:
    def __init__(self,config,monitor):
        self.config=config; self.monitor=monitor
        self.root=Path(config['data_root']); self.folder=self.root/'goat'/config['experiment_id']
        self.out=self.folder/'training_graphs_v3'; self.out.mkdir(exist_ok=True)
        self.manifest=self.folder/'mel_cache_v1/manifest.json'
        seal=read(self.folder/'data_admission_masked_v5.json')
        admission=read(self.folder/'queue_admission_reference_graphs.json')
        if not seal['data_admitted'] or not admission['admitted']: raise ValueError('Data or queue admission missing')
        if digest(self.manifest)!=seal['manifest_sha256']: raise ValueError('Sealed manifest changed')
        modules=('queue_driver','task_launcher_graphs','probe_launcher','gpu_worker','feature_worker','eval_worker',
                 'core','engine','protocol','official_backend','view_backend','graph_backend','artifact_io')
        self.code={str(Path(__file__).with_name(n+'.py')):digest(Path(__file__).with_name(n+'.py')) for n in modules}
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']).decode().strip()
        self.registration=dict(config=config,backend=BACKEND,code=self.code,driver=driver,
            data_seal_sha256=digest(self.folder/'data_admission_masked_v5.json'),
            admission_sha256=digest(self.folder/'queue_admission_reference_graphs.json'),
            plan=dict(base_models=3,base_epochs=5,head_epochs=10,initial_pairs=3,extra_windows=[33,129,257],
                      t1_control=True,lr=[.0001,.0003,.001],wd=[0,.0001],new_grid_runs=5,
                      final_head_seeds=[43,44],final_control_seeds=[43,44],planned_total_head_fits=19,
                      val_only_selection=True,tolerance=.002,test_only_after_final_registry=True))
        pin(self.out/'registration.json',self.registration)
        self.fits={}; self.features={}

    def guard(self):
        resource_check(self.monitor,self.folder,self.config)
        for path,sha in self.code.items():
            if digest(path)!=sha: raise ValueError('Pinned queue code changed: '+path)
        ledger=read(self.folder/'gpu_budget_72h.json')
        if ledger['used_seconds']>=72*3600: raise InterruptedError('72 GPU-hour hard budget exhausted')

    def task(self,out,module,request=None,args=None):
        self.guard(); out.mkdir(parents=True,exist_ok=True)
        if request is not None:
            request=dict(request,queue_registration_sha256=digest(self.out/'registration.json'))
            pin(out/'request.json',request)
            args=['--request',linux_path(out/'request.json')]
        before=read(self.folder/'gpu_budget_72h.json')['used_seconds']
        self.monitor.event('registered_task_started',directory=str(out),module=module)
        try: report=launch(self.config,out,module,args or [],self.monitor,BACKEND)
        finally:
            after=read(self.folder/'gpu_budget_72h.json')['used_seconds']
            with (self.out/'gpu_task_accounting.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(dict(time=time.time(),directory=str(out),charged_gpu_seconds=max(0,after-before)))+'\n')
        self.monitor.event('registered_task_completed',directory=str(out),module=module)
        return report

    def fit(self,model,kind='base',window=65,lr=.0003,wd=0,seed=42):
        identifier=f'{model}_{kind}_T{window}_lr{lr:g}_wd{wd:g}_seed{seed}'
        if identifier in self.fits: return self.fits[identifier]
        manifest=self.manifest if kind=='base' else self.features[model]
        request=dict(kind=kind,model=model,window=window,lr=lr,wd=wd,seed=seed,epochs=5 if kind=='base' else 10,
                     manifest=str(manifest),manifest_sha256=digest(manifest),backend=BACKEND)
        if kind!='base': request['feature_dim']=read(manifest)['feature_dim']
        out=self.out/('bases' if kind=='base' else 'heads')/identifier
        report=self.task(out,'goat_stage.training.gpu_worker',request)
        actual_request=read(out/'request.json')
        if digest(out/'best_checkpoint.pt')!=report['best_sha256'] or digest(out/'last_checkpoint.pt')!=report['last_sha256']:
            raise ValueError('Completed model checkpoint changed')
        fit=dict(id=identifier,model=model,kind=kind,window=window,seed=seed,
                 score=report['best_val_macro_item_active_f1'],cost_seconds=report['elapsed_seconds'],
                 checkpoint=str(out/'best_checkpoint.pt'),sha256=report['best_sha256'],request=actual_request,
                 report=str(out/'report.json'),report_sha256=digest(out/'report.json'))
        self.fits[identifier]=fit
        return fit

    def run(self):
        bases=[self.fit(name) for name in NAMES]
        frozen={r['model']:dict(checkpoint=r['checkpoint'],sha256=r['sha256'],val_score=r['score']) for r in bases}
        pin(self.out/'frozen_registry.json',frozen)
        for name in NAMES:
            out=self.out/'features'/name
            request=dict(model=name,backend=BACKEND,manifest=str(self.manifest),manifest_sha256=digest(self.manifest),
                         frozen_registry=str(self.out/'frozen_registry.json'),frozen_registry_sha256=digest(self.out/'frozen_registry.json'))
            self.task(out,'goat_stage.training.feature_worker',request)
            self.features[name]=out/'manifest.json'
        initial=[]
        for name in NAMES:
            initial.extend((self.fit(name,'pointwise'),self.fit(name,'mamba')))
        initial_mamba=[r for r in initial if r['kind']=='mamba']
        winner=select_best(initial_mamba)
        pin(self.out/'hybrid_selection.json',dict(winner=winner['id'],candidates=[r['id'] for r in initial_mamba],val_only=True))
        window_candidates=[winner]+[self.fit(winner['model'],'mamba',window=t) for t in (33,129,257)]
        window=select_best(window_candidates)
        pin(self.out/'window_selection.json',dict(winner=window['id'],window=window['window'],val_only=True))
        t1=self.fit(winner['model'],'mamba',window=1)
        grid=[self.fit(winner['model'],'mamba',window=window['window'],lr=lr,wd=wd)
              for lr in (.0001,.0003,.001) for wd in (0,.0001)]
        selected=select_best(grid)
        pin(self.out/'final_selection.json',dict(winner=selected['id'],val_only=True,request=selected['request']))
        confirmations=[]
        for seed in (43,44):
            confirmations.append(self.fit(winner['model'],'mamba',window=selected['window'],
                lr=selected['request']['lr'],wd=selected['request']['wd'],seed=seed))
            confirmations.append(self.fit(winner['model'],'pointwise',seed=seed))
        if len(self.fits)!=22: raise ValueError('Finite plan did not produce exactly3 bases and19 head fits')
        # Only the predeclared comparisons are opened on Test, not every searched checkpoint.
        comparisons={r['id']:r for r in bases+initial+[t1,selected]+confirmations}
        registry=dict(all_checkpoints_frozen_before_test=True,backend=BACKEND,
                      queue_registration_sha256=digest(self.out/'registration.json'),
                      all_fits=sorted(self.fits.values(),key=lambda r:r['id']),
                      comparisons=sorted(comparisons.values(),key=lambda r:r['id']))
        pin(self.out/'final_registry.json',registry)
        result=self.task(self.out/'final_test','goat_stage.training.eval_worker',
                         args=['--registry',linux_path(self.out/'final_registry.json')])
        bootstrap=paired_bootstrap({r['id']:r['items'] for r in result['comparisons']})
        atomic_json_save(bootstrap,self.out/'paired_bootstrap.json')
        ledger=read(self.folder/'gpu_budget_72h.json')
        complete=dict(compute_complete=True,final_report_pdf_qa_complete=False,
                      fits=22,base_fits=3,head_fits=19,test_comparisons=len(result['comparisons']),
                      gpu_used_seconds=ledger['used_seconds'],gpu_limit_hours=72,
                      final_registry_sha256=digest(self.out/'final_registry.json'),
                      final_test_sha256=digest(self.out/'final_test/report.json'),
                      bootstrap_sha256=digest(self.out/'paired_bootstrap.json'),
                      next_action='Generate JSON/Markdown/PDF, real curves/errors/source index; inspect every PNG PDF page, then pause only the GOAT heartbeat. No further training.')
        atomic_json_save(complete,self.out/'compute_complete.json')
        self.monitor.update(phase='Registered computation complete; final report and PDF QA pending',compute_complete=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--stop',action='store_true'); parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(); config=read(CONFIG); directory=Path(config['data_root'])/'monitors/goat_mamba/queue'
    directory.mkdir(parents=True,exist_ok=True)
    if args.stop:
        (directory/'stop.request').touch(); return
    if (directory/'status.json').exists():
        old=read(directory/'status.json')
        if old['state'] in ('running','waiting') and alive(old['pid']): raise ValueError('GOAT queue already running')
    if (directory/'stop.request').exists() and not args.resume:
        raise ValueError('A recorded user stop requires explicitly authorized --resume')
    with Monitor(directory,'goat_registered_queue',gpu_limit_hours=72) as monitor,stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_registered_queue',monitor),keep_awake(): Queue(config,monitor).run()


if __name__=='__main__': main()
