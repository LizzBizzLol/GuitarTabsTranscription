"""Observed installation in a dedicated WSL distro; no CUDA jobs or host changes."""
import hashlib
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from audio_utils import atomic_json_save
from experiment_runner import stage_logs
from process_monitor import Monitor
from workflow_lock import waiting_workflow_lease
from goat_stage.common import CONFIG,digest,pin,read,resource_check

BASE='https://cloud-images.ubuntu.com/wsl/releases/24.04/current/'
IMAGE='ubuntu-noble-wsl-amd64-24.04lts.rootfs.tar.gz'
SHA='2a790896740b14d637dbdc583cce1ba081ac53b9e9cdb46dc09a2f73abbd9934'


def command(args,folder,monitor,config,phase):
    monitor.update(phase=phase,completed=0,total=0)
    with (folder/'commands.log').open('ab') as stream:
        stream.write(('\nCOMMAND '+repr(args)+'\n').encode()); stream.flush()
        process=subprocess.Popen(args,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        monitor.event('child_started',child_pid=process.pid,phase=phase)
        try:
            while process.poll() is None:
                resource_check(monitor,folder,config)
                time.sleep(.5)
        except BaseException:
            process.terminate(); process.wait()
            raise
        if process.returncode:
            raise RuntimeError(f'{phase} failed with exit {process.returncode}; see {folder / "commands.log"}')
        monitor.event('child_complete',phase=phase)


def run(config,monitor):
    folder=Path(config['data_root'])/'environments/goat_wsl'
    folder.mkdir(exist_ok=True)
    pin(folder/'setup_registration.json',dict(distro=config['wsl_distro'],image=BASE+IMAGE,
                                             image_sha256=SHA,code_sha256=digest(__file__),
                                             torch='2.5.1+cu121',mamba='2.2.4 Mamba-1 module',causal_conv1d='1.5.0.post8',
                                             host_driver_or_power_changes=False))
    image=folder/IMAGE
    if not image.exists():
        partial=image.with_suffix(image.suffix+'.partial')
        size=partial.stat().st_size if partial.exists() else 0
        request=urllib.request.Request(BASE+IMAGE,headers={'Range':f'bytes={size}-'} if size else {})
        with urllib.request.urlopen(request,timeout=60) as response:
            append=size and response.status==206
            if not append: size=0
            total=size+int(response.headers.get('Content-Length','0'))
            with partial.open('ab' if append else 'wb') as stream:
                while block:=response.read(4*2**20):
                    stream.write(block); size+=len(block)
                    resource_check(monitor,folder,config)
                    monitor.update(phase='Download official Ubuntu WSL image',completed=size,total=total,unit='bytes')
                stream.flush(); os.fsync(stream.fileno())
        if digest(partial)!=SHA: raise ValueError('Ubuntu official SHA256 mismatch')
        os.replace(partial,image)
    if digest(image)!=SHA: raise ValueError('Cached Ubuntu image changed')
    distro=config['wsl_distro']
    listing=subprocess.check_output(['wsl','--list','--quiet']).decode('utf-16-le').replace('\x00','')
    if distro not in listing.split():
        command(['wsl','--import',distro,str(folder/'distro'),str(image),'--version','2'],folder,monitor,config,'Import dedicated Ubuntu WSL2')
    # Never set the host's default distro, install a driver or request a reboot.
    probe=['wsl','-d',distro,'--user','root','--exec','sh','-lc']
    command(probe+['uname -a; cat /etc/os-release; test -e /dev/dxg'],folder,monitor,config,'Verify dedicated WSL2 and GPU device presence (no CUDA allocation)')
    stages=[
        ('apt', 'export DEBIAN_FRONTEND=noninteractive; apt-get update && apt-get install -y python3-venv python3-dev ca-certificates libsndfile1 libgomp1'),
        ('venv','test -x /opt/goat/bin/python || python3 -m venv /opt/goat'),
        ('torch','/opt/goat/bin/pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121'),
        ('deps','/opt/goat/bin/pip install numpy==1.26.4 scipy==1.14.1 soundfile==0.12.1 psutil==6.1.0 matplotlib==3.9.2 einops==0.8.0 packaging==26.0 ninja==1.11.1.4 transformers==4.46.3'),
        ('causal','/opt/goat/bin/pip install --no-deps https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.0.post8/causal_conv1d-1.5.0.post8%2Bcu12torch2.5cxx11abiFALSE-cp312-cp312-linux_x86_64.whl'),
        ('mamba','/opt/goat/bin/pip install --no-deps https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4%2Bcu12torch2.5cxx11abiFALSE-cp312-cp312-linux_x86_64.whl'),
        ('freeze','/opt/goat/bin/pip check && /opt/goat/bin/pip freeze && /opt/goat/bin/python -c "import torch; from mamba_ssm.modules.mamba_simple import Mamba; print(torch.__version__, Mamba)"')]
    for name,script in stages:
        receipt=folder/(name+'_complete.json')
        if receipt.exists(): continue
        command(probe+[script],folder,monitor,config,'WSL environment: '+name)
        atomic_json_save(dict(complete=True,command=script),receipt)
    atomic_json_save(dict(complete=True,gpu_tested=False,gpu_seconds=0,distro=distro),folder/'report.json')


def main():
    config=read(CONFIG)
    directory=Path(config['data_root'])/'monitors/goat_mamba/wsl_setup'
    with Monitor(directory,'goat_wsl_environment') as monitor,stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_wsl_environment',monitor): run(config,monitor)


if __name__=='__main__': main()
