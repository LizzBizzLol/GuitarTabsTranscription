"""Read-only CPU audit queued after a specific Dev training process."""
import argparse
import time
from pathlib import Path

import torch

import models
from audio_utils import atomic_json_save
from process_monitor import Monitor, alive, read_json_snapshot
from training_artifacts import compare_histories

NAMES = ('TabCNNBaseline', 'FullFrequencyUNet', 'TruncatedFrequencyUNet',
         'AdditiveFrequencyEncoder')


def audit(folder, monitor):
    report = read_json_snapshot(folder / 'report.json')
    if not report.get('complete') or len(report['reports']) != 4:
        raise ValueError('Training report is incomplete')
    rows = []
    for index, name in enumerate(NAMES):
        monitor.update(last_success=name, completed=index, total=4, phase='audit')
        local = folder / name
        result = read_json_snapshot(local / 'result.json')
        curves = read_json_snapshot(local / 'artifacts' / 'curves.json')
        if not result['complete'] or len(result['history']) != 5 or curves['history'] != result['history']:
            raise ValueError(f'{name}: inconsistent five-epoch history')
        model = getattr(models, name)()
        for filename in ('last_checkpoint.pt', 'best_checkpoint.pt'):
            state = torch.load(local / filename, map_location='cpu', weights_only=True)
            model.load_state_dict(state['model_state_dict'], strict=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            optimizer.load_state_dict(state['optimizer_state_dict'])
            if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
                raise ValueError(f'{name}: nonfinite checkpoint')
            if filename.startswith('last') and (state['epoch'] != 5 or state['next_batch'] != 0
                                               or state['history'] != result['history']):
                raise ValueError(f'{name}: unfinished checkpoint')
        for epoch in range(6):
            for sample in range(3):
                path = local / 'artifacts' / f'features_epoch_{epoch:03d}_sample_{sample:02d}.png'
                if not path.is_file():
                    raise ValueError(f'Missing feature map: {path}')
        rows.append(result)
        monitor.event('model_verified', model=name)
    compare_histories(folder, curves['cohort'], pattern='*/artifacts/curves.json')
    output = folder / 'post_training'
    output.mkdir(exist_ok=True)
    atomic_json_save(dict(complete=True, device='cpu', test_used=False, reports=rows), output / 'audit.json')
    lines = ['# Dev training audit', '', 'All four models completed five epochs. CPU checkpoint audit; Test not used.', '',
             '| Model | Last Val F1 | Best Val F1 | Best epoch |', '|---|---:|---:|---:|']
    lines += [f"| {r['model']} | {r['last']['active_f1']:.4f} | {r['best']['active_f1']:.4f} | {r['best_epoch']} |" for r in rows]
    lines += ['', 'Sources: ../report.json, model/result.json, model/artifacts/curves.json.',
              'Timing and memory: audit.json reports[].runtime; no missing measurements inferred.',
              '', '## Images', '', '![Epoch comparison](../model_comparison.png)', '']
    for name in NAMES:
        lines += [f'## {name}', f'![Learning curves](../{name}/artifacts/learning_curves.png)',
                  f'![Step loss](../{name}/artifacts/step_loss.png)',
                  f'![Before](../{name}/artifacts/features_epoch_000_sample_00.png)',
                  f'![After epoch 5](../{name}/artifacts/features_epoch_005_sample_00.png)', '']
    lines += ['Feature maps show activations, not proven tonic/overtones detectors.']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    monitor.update(completed=4, total=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--training-status', type=Path, required=True)
    parser.add_argument('--monitor', type=Path, required=True)
    args = parser.parse_args()
    with Monitor(args.monitor, 'dev_post_report') as monitor:
        monitor.update(state='waiting', phase='Waiting for Dev training', total=4)
        while True:
            if monitor.stopping():
                raise InterruptedError('Post-training report stopped; training untouched')
            status = read_json_snapshot(args.training_status)
            state = status['state']
            if state == 'completed':
                break
            if state in ('error', 'stopped') or not alive(status['pid']):
                output = args.experiment / 'post_training'
                output.mkdir(exist_ok=True)
                atomic_json_save(dict(complete=False, training_status=status,
                                      reason='Training failed, stopped or lost'), output / 'failure.json')
                raise RuntimeError('Training did not finish successfully; failure.json saved')
            time.sleep(1)
        monitor.update(state='running', phase='CPU audit')
        audit(args.experiment, monitor)


if __name__ == '__main__':
    main()
