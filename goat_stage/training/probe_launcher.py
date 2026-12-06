"""Windows owner of the cross-WSL GPU lease and persistent awake-time budget."""
from contextlib import contextmanager
import argparse
import ctypes
import os
import math
from pathlib import Path
import subprocess
import threading
import time

from audio_utils import atomic_json_save
from dev_architecture_train import keep_awake
from experiment_runner import stage_logs
from process_monitor import Monitor
from workflow_lock import waiting_workflow_lease
from goat_stage.common import CONFIG,digest,pin,read,resource_check


def awake_seconds():
    value=ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(value)):
        raise ctypes.WinError()
    return value.value/10000000


@contextmanager
def measured_budget(path,stage):
    ledger=read(path)
    if ledger['limit_seconds']!=72*3600 or not math.isfinite(ledger['used_seconds']) or ledger['used_seconds']<0:
        raise ValueError('Invalid separate 72-hour ledger')
    if ledger['active']: raise ValueError('Active ledger must be reconciled before resume')
    if ledger['used_seconds']>=ledger['limit_seconds']: raise InterruptedError('72h GPU limit exhausted')
    ledger.update(active=True,stage=stage,pid=os.getpid(),clock='Windows QueryUnbiasedInterruptTime')
    atomic_json_save(ledger,path)
    quit=threading.Event(); failure=[]; last=awake_seconds(); lock=threading.Lock()
    def tick():
        nonlocal last
        with lock:
            now=awake_seconds(); ledger['used_seconds']+=max(0,now-last); last=now
            atomic_json_save(ledger,path)
    def heartbeat():
        try:
            while not quit.wait(.5): tick()
        except BaseException as exc: failure.append(exc)
    worker=threading.Thread(target=heartbeat,daemon=True); worker.start()
    try: yield ledger,failure
    finally:
        quit.set(); worker.join(); tick()
        if not ledger.get('unreconciled_worker'): ledger['active']=False
        atomic_json_save(ledger,path)


def linux_path(path):
    path=Path(path).resolve()
    return '/mnt/'+path.drive[0].lower()+'/'+path.as_posix()[3:]


def run(config,monitor,backend):
    root=Path(config['data_root']); folder=root/'goat'/config['experiment_id']
    out=folder/('cuda_compatibility' if backend=='official_fused' else 'cuda_compatibility_reference'); out.mkdir(exist_ok=True)
    if not read(root/'environments/goat_wsl/report.json')['complete']: raise ValueError('WSL environment incomplete')
    pin(out/'registration.json',dict(code={str(p):digest(p) for p in
        (Path(__file__),Path(__file__).with_name('gpu_probe.py'),Path(__file__).with_name('core.py'),Path(__file__).with_name('engine.py'),Path(__file__).with_name('official_backend.py'))},
        environment_registration_sha256=digest(root/'environments/goat_wsl/setup_registration.json'),
        fixture=True,official_mamba1=True,backend=backend,strict_determinism=True))
    if (out/'report.json').exists():
        report=read(out/'report.json')
        if report['complete'] and report['compatible']: return
        raise ValueError('Prior incompatibility needs investigation, not a blind rerun')
    if (out/'error.json').exists(): raise ValueError('Prior probe error requires investigation before a new registered attempt')
    command=['wsl','-d',config['wsl_distro'],'--cd','/mnt/d/GuitarTabsTranscription','--exec',
             '/opt/goat/bin/python','-u','-m','goat_stage.training.gpu_probe','--output',linux_path(out),'--backend',backend]
    with measured_budget(folder/'gpu_budget_72h.json','official_mamba1_compatibility') as (ledger,failure):
        with (out/'worker.stdout.log').open('ab') as stdout,(out/'worker.stderr.log').open('ab') as stderr:
            child=subprocess.Popen(command,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                while child.poll() is None:
                    if failure: raise failure[0]
                    resource_check(monitor,folder,config)
                    monitor.update(phase='Official Mamba-1 CUDA forward/backward and strict repeatability',
                                   gpu_hours_used=ledger['used_seconds']/3600,worker_pid=child.pid)
                    if ledger['used_seconds']>=ledger['limit_seconds']:
                        raise InterruptedError('72h limit during compatibility fixture')
                    time.sleep(.5)
                if child.returncode: raise RuntimeError('WSL Mamba compatibility failed; inspect worker.stderr.log and error.json')
            finally:
                if child.poll() is None:
                    # This is a disposable compatibility fixture, not training.
                    identity=out/'worker_identity.json'
                    if identity.exists():
                        pid=int(read(identity)['pid'])
                        prefix=['wsl','-d',config['wsl_distro'],'--exec']
                        cmdline=subprocess.run(prefix+['cat',f'/proc/{pid}/cmdline'],capture_output=True).stdout.decode(errors='replace')
                        if 'goat_stage.training.gpu_probe' in cmdline and linux_path(out) in cmdline:
                            subprocess.run(prefix+['kill','-TERM',str(pid)],check=True)
                            child.wait()
                        elif not cmdline:
                            child.wait()
                        else:
                            ledger['unreconciled_worker']=True
                            raise RuntimeError('Worker PID identity differs; GPU ledger remains active for audit')
                    else:
                        ledger['unreconciled_worker']=True
                        raise RuntimeError('Cannot prove WSL worker stopped; GPU ledger remains active for audit')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--backend',choices=('official_fused','official_reference'),default='official_fused')
    args=parser.parse_args()
    config=read(CONFIG); directory=Path(config['data_root'])/'monitors/goat_mamba'/('compatibility' if args.backend=='official_fused' else 'compatibility_reference')
    with Monitor(directory,'goat_cuda_compatibility',gpu_limit_hours=72) as monitor,stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_cuda_compatibility',monitor),keep_awake(): run(config,monitor,args.backend)


if __name__=='__main__': main()
