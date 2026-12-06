"""Windows supervision for one registered WSL GPU task under the shared lease."""
import argparse
from pathlib import Path
import subprocess
import time

from audio_utils import atomic_json_save
from dev_architecture_train import keep_awake
from experiment_runner import stage_logs
from process_monitor import Monitor
from workflow_lock import waiting_workflow_lease
from goat_stage.common import CONFIG,digest,pin,read,resource_check
from .probe_launcher import measured_budget,linux_path


def launch(config,out,module,args,monitor,backend):
    root=Path(config['data_root']); folder=root/'goat'/config['experiment_id']
    out.mkdir(parents=True,exist_ok=True)
    proof=folder/'cuda_compatibility_reference_graphs/report.json'
    compatible=read(proof)
    if not compatible['compatible'] or not compatible.get('exact_cuda_resume') or not compatible['parity']['gradients_equal']:
        raise ValueError('Official backend compatibility/exact-resume not established')
    pin(out/'registration.json',dict(module=module,args=args,backend=backend,compatibility_sha256=digest(proof),
        data_admission_sha256=digest(folder/'data_admission_masked_v5.json'),
        code={str(p):digest(p) for p in [Path(__file__).with_name(n+'.py') for n in
            dict.fromkeys((Path(__file__).stem,'probe_launcher','core','engine','official_backend','view_backend','graph_backend',*(('pilot_worker',) if module.endswith('graph_pilot_worker') else ()),module.rsplit('.',1)[-1]))]},
        existing_code={str(Path(__file__).resolve().parents[2]/n):digest(Path(__file__).resolve().parents[2]/n)
                       for n in ('models.py','audio_utils.py','train_utils.py','workflow_lock.py','process_monitor.py','dev_architecture_train.py','experiment_runner.py')}))
    if (out/'report.json').exists():
        result=read(out/'report.json')
        if result.get('complete'): return result
        raise ValueError('Incomplete report needs investigation')
    command=['wsl','-d',config['wsl_distro'],'--cd','/mnt/d/GuitarTabsTranscription','--exec','/opt/goat/bin/python','-u','-m',module,
             '--output',linux_path(out),'--backend',backend,*args]
    with measured_budget(folder/'gpu_budget_72h.json',module) as (ledger,failure):
        with (out/'worker.stdout.log').open('ab') as stdout,(out/'worker.stderr.log').open('ab') as stderr:
            child=subprocess.Popen(command,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            stopping_error=None
            try:
                while child.poll() is None:
                    try:
                        if failure: raise failure[0]
                        resource_check(monitor,folder,config)
                        if ledger['used_seconds']>=ledger['limit_seconds']: raise InterruptedError('72 active GPU-hour limit exhausted')
                    except BaseException as exc:
                        stopping_error=exc; (out/'stop.request').touch()
                    fields=dict(phase=module,gpu_hours_used=ledger['used_seconds']/3600,worker_pid=child.pid)
                    if (out/'progress.json').exists(): fields.update(read(out/'progress.json'))
                    fields.pop('heartbeat',None); monitor.update(**fields)
                    time.sleep(.5)
                if stopping_error: raise stopping_error
                if child.returncode: raise RuntimeError('Registered WSL worker failed; inspect '+str(out/'worker.stderr.log'))
            finally:
                if child.poll() is None:
                    identity=out/'worker_identity.json'
                    if identity.exists():
                        pid=int(read(identity)['pid']); prefix=['wsl','-d',config['wsl_distro'],'--exec']
                        cmdline=subprocess.run(prefix+['cat',f'/proc/{pid}/cmdline'],capture_output=True).stdout.decode(errors='replace')
                        if module in cmdline and linux_path(out) in cmdline:
                            subprocess.run(prefix+['kill','-TERM',str(pid)],check=True); child.wait()
                        elif not cmdline: child.wait()
                        else:
                            ledger['unreconciled_worker']=True
                            raise RuntimeError('Cannot prove registered WSL worker stopped; budget stays active')
                    else:
                        ledger['unreconciled_worker']=True
                        raise RuntimeError('Missing WSL worker identity; budget stays active for audit')
    result=read(out/'report.json')
    if not result['complete']: raise ValueError('Worker exited without a complete receipt')
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--backend',choices=('official_reference_graphs',),required=True)
    args=parser.parse_args(); config=read(CONFIG)
    root=Path(config['data_root']); folder=root/'goat'/config['experiment_id']
    directory=root/'monitors/goat_mamba/resource_pilots_graphs'
    with Monitor(directory,'goat_resource_pilots',gpu_limit_hours=72) as monitor,stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_resource_pilots',monitor),keep_awake():
            report=launch(config,folder/('resource_pilots_'+args.backend),'goat_stage.training.graph_pilot_worker',
                          ['--manifest',linux_path(folder/'mel_cache_v1/manifest.json')],monitor,args.backend)
            used=read(folder/'gpu_budget_72h.json')['used_seconds']
            forecast=used+1.3*report['remaining_seconds']+3600
            result=dict(admitted=forecast<=66*3600,used_seconds=used,forecast_total_seconds=forecast,
                        reserve_hours=6,limit_hours=72,backend=args.backend,pilot_report_sha256=digest(folder/('resource_pilots_'+args.backend)/'report.json'))
            pin(folder/'queue_admission_reference_graphs.json',result)
            monitor.update(phase='Queue admitted' if result['admitted'] else 'Blocked: forecast exceeds66h',admission=result)


if __name__=='__main__': main()
