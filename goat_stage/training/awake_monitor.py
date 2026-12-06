"""Temporary Windows execution request while registered GOAT workers are alive."""
from pathlib import Path
import time
from dev_architecture_train import keep_awake
from experiment_runner import stage_logs
from process_monitor import Monitor,alive
from goat_stage.common import CONFIG,read


def main():
    config=read(CONFIG); root=Path(config['data_root'])/'monitors/goat_mamba'
    directory=root/'keep_awake'
    if (directory/'status.json').exists():
        previous=read(directory/'status.json')
        if previous['state']=='running' and alive(previous['pid']): return
    names=('wsl_setup','compatibility','compatibility_reference','resource_pilots','queue','cpu_preparation')
    with Monitor(directory,'goat_temporary_execution_request',power_plan_changed=False) as monitor,stage_logs(directory),keep_awake():
        while not monitor.stopping():
            active=[]
            for name in names:
                path=root/name/'status.json'
                if not path.exists(): continue
                try: state=read(path)
                except (OSError,ValueError): continue
                if state['state'] in ('running','waiting') and alive(state['pid']): active.append(name)
            monitor.update(phase='Temporary system-awake request',active_workers=active)
            if not active: break
            time.sleep(2)


if __name__=='__main__': main()
