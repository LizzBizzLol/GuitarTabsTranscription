"""Separate registered attempt for a strict reference autograd optimization."""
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


def main():
    config=read(CONFIG); root=Path(config['data_root']); folder=root/'goat'/config['experiment_id']
    out=folder/'cuda_compatibility_reference_graphs'; out.mkdir(exist_ok=True)
    directory=root/'monitors/goat_mamba/compatibility_graphs'
    with Monitor(directory,'goat_reference_graph_compatibility',gpu_limit_hours=72) as monitor,stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_reference_graph_compatibility',monitor),keep_awake():
            pin(out/'registration.json',dict(purpose='Unchanged official reference equations, shared views and PyTorch CUDA Graph replay only',
                prior_reference_sha256=digest(folder/'cuda_compatibility_reference_views/report.json'),
                code={str(p):digest(p) for p in [Path(__file__).with_name(n+'.py') for n in
                    ('graph_probe_launcher','graph_probe_worker','graph_backend','view_backend','official_backend','gpu_probe','probe_launcher','core','engine')]}))
            if (out/'report.json').exists():
                if read(out/'report.json').get('compatible'): return
                raise ValueError('Prior attempt requires investigation')
            if (out/'error.json').exists(): raise ValueError('Prior attempt error must be investigated before another revision')
            command=['wsl','-d',config['wsl_distro'],'--cd','/mnt/d/GuitarTabsTranscription','--exec','/opt/goat/bin/python','-u',
                     '-m','goat_stage.training.graph_probe_worker','--output',linux_path(out)]
            with measured_budget(folder/'gpu_budget_72h.json','reference_view_compatibility') as (ledger,failures):
                with (out/'worker.stdout.log').open('ab') as stdout,(out/'worker.stderr.log').open('ab') as stderr:
                    child=subprocess.Popen(command,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                    try:
                        while child.poll() is None:
                            if failures: raise failures[0]
                            resource_check(monitor,folder,config)
                            if ledger['used_seconds']>=ledger['limit_seconds']: raise InterruptedError('72h budget exhausted')
                            monitor.update(phase='Strict official reference parity/repeat/resume with shared views',gpu_hours_used=ledger['used_seconds']/3600)
                            time.sleep(.5)
                        if child.returncode: raise RuntimeError('Reference view optimization failed; inspect worker stderr and error.json')
                    finally:
                        if child.poll() is None:
                            identity=out/'worker_identity.json'
                            if not identity.exists():
                                ledger['unreconciled_worker']=True; raise RuntimeError('Missing worker identity; GPU ledger stays active')
                            pid=int(read(identity)['pid']); prefix=['wsl','-d',config['wsl_distro'],'--exec']
                            cmdline=subprocess.run(prefix+['cat',f'/proc/{pid}/cmdline'],capture_output=True).stdout.decode(errors='replace')
                            if 'goat_stage.training.graph_probe_worker' in cmdline and linux_path(out) in cmdline:
                                subprocess.run(prefix+['kill','-TERM',str(pid)],check=True); child.wait()
                            elif not cmdline: child.wait()
                            else:
                                ledger['unreconciled_worker']=True; raise RuntimeError('WSL identity differs; ledger stays active')


if __name__=='__main__': main()
