"""Isolated CPU artifacts may overlap WSL package download, never a GPU job.

This writes only the GOAT preview/cache directories. It does not mutate the WSL
environment, source audio, targets or any pinned experiment module.
"""
from pathlib import Path
from experiment_runner import stage_logs
from process_monitor import Monitor,alive
from goat_stage.common import CONFIG,read
from goat_stage.reconciliation.masked_preview import run as preview
from .mel_cache import run as mel_cache


def main():
    config=read(CONFIG); directory=Path(config['data_root'])/'monitors/goat_mamba/cpu_preparation'
    if (directory/'status.json').exists():
        old=read(directory/'status.json')
        if old['state']=='running' and alive(old['pid']): raise ValueError('CPU preparation already running')
    with Monitor(directory,'goat_isolated_cpu_preparation',cuda=False) as monitor,stage_logs(directory):
        preview(config,monitor)
        mel_cache(config,monitor)


if __name__=='__main__': main()
