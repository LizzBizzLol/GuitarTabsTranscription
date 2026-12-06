"""Registered supervision-only repair; original scientific identity is unchanged."""
from pathlib import Path
import sys
import time

from audio_utils import atomic_json_save
from goat_stage.common import CONFIG, digest, pin, read
from process_monitor import alive
from .shared_status_reader import read_json_shared


def register_extension():
    config = read(CONFIG)
    folder = Path(config['data_root']) / 'goat' / config['experiment_id']
    out = folder / 'training_graphs_v3'
    original = read(out / 'registration.json')
    for path, expected in original['code'].items():
        if digest(path) != expected:
            raise ValueError('Original registered code changed: ' + path)
    code = {str(p): digest(p) for p in (Path(__file__), Path(__file__).with_name('shared_status_reader.py'))}
    probe = read(folder / 'supervision_io_probe/report.json')
    if not probe['complete'] or probe['wsl_writes'] != 1000 or probe['windows_reads'] < 1000:
        raise ValueError('Cross-platform status IO probe incomplete')
    extension = dict(
        purpose='Windows JSON reads: FILE_SHARE_DELETE and bounded permission/DrvFS rename-gap retry only',
        io_probe_sha256=digest(folder / 'supervision_io_probe/report.json'),
        original_registration_sha256=digest(out / 'registration.json'), code=code,
        replaced_runtime_binding='goat_stage.training.task_launcher_graphs.read',
        scientific_code_data_backend_requests_unchanged=True,
        checkpoint_identity_checks_unchanged=True, budget_reset=False)
    pin(out / 'supervision_extension_v1.json', extension)
    return config, folder, out


def audit_resume(config, folder, out):
    status_path = Path(config['data_root']) / 'monitors/goat_mamba/queue/status.json'
    status = read(status_path)
    if status['state'] in ('running', 'waiting') and alive(status['pid']):
        raise ValueError('Registered queue already alive')
    if read(folder / 'gpu_budget_72h.json')['active']:
        raise ValueError('GPU budget still active; reconcile worker before resume')
    import torch
    anchors = []
    for checkpoint in sorted(out.glob('bases/*/last_checkpoint.pt')) + sorted(out.glob('heads/*/last_checkpoint.pt')):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        request = read(checkpoint.parent / 'request.json')
        if saved['identity']['request'] != request:
            raise ValueError('Checkpoint/request identity changed')
        if digest(Path(request['manifest'])) != request['manifest_sha256']:
            raise ValueError('Registered cache manifest changed')
        for value in saved['model'].values():
            if not torch.isfinite(value).all():
                raise ValueError('Nonfinite saved model')
        anchors.append(dict(path=str(checkpoint), sha256=digest(checkpoint),
            epoch=saved['epoch'], next_batch=saved['next_batch'], step=saved['global_step'],
            optimizer_states=len(saved['optimizer']['state'])))
    atomic_json_save(dict(time=time.time(), anchors=anchors,
        extension_sha256=digest(out / 'supervision_extension_v1.json'),
        budget_used_seconds=read(folder / 'gpu_budget_72h.json')['used_seconds']),
        out / f'supervision_resume_audit_{time.time_ns()}.json')


def main():
    from . import queue_driver, task_launcher_graphs
    if '--stop' in sys.argv:
        queue_driver.main()
        return
    config, folder, out = register_extension()
    audit_resume(config, folder, out)
    task_launcher_graphs.read = read_json_shared
    queue_driver.main()


if __name__ == '__main__':
    main()
