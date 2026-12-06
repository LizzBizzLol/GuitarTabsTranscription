"""Shared Test clips selected from labels alone, with real model activations."""
from pathlib import Path

import numpy as np
import torch

from .artifact_io import atomic_json_save
from .e2e_model import CORE, TUNING

CLIP = 2 * CORE


def clips(data):
    choices = {}
    offset = 0
    for index, record in enumerate(data.records):
        block_count = (record['frames'] + CORE - 1) // CORE
        if record['version'] == 'di':
            _, labels, mask = data.arrays(index)
            active = mask & (labels < 25)
            pitch = labels.astype(int) + TUNING
            ambiguous = ((pitch[..., None] - TUNING >= 0) &
                         (pitch[..., None] - TUNING < 25)).sum(-1) > 1
            onset = active[1:] & (~active[:-1] | (labels[1:] != labels[:-1]))
            notes = active.sum(-1)
            for start in range(0, len(labels) - CLIP + 1, CORE):
                sl = slice(start, start + CLIP)
                scores = {'simple': int((notes[sl] == 1).sum()),
                          'polyphonic': int((notes[sl] >= 2).sum()),
                          'ambiguous': int((active[sl] & ambiguous[sl]).sum()),
                          'transitions': int(onset[sl].sum())}
                for name, score in scores.items():
                    if score > choices.get(name, (0,))[0]:
                        choices[name] = (score, index, start, offset + start // CORE)
        offset += block_count
    return choices


@torch.no_grad()
def capture(out, model, data):
    model.eval()
    choices = clips(data)
    manifest = {}
    for name, (score, index, start, block) in choices.items():
        features, labels, mask = data.arrays(index)
        region = slice(start, start + CLIP)
        activations = {}
        handles = []

        def attach(tag, module):
            def save(_, inputs, output):
                value = output.detach().float().cpu()
                # Average channels only for frequency feature maps, retaining time × frequency.
                display = value.mean(1) if value.ndim == 3 and tag != 'mamba_ssm' else value
                activations[tag] = (list(value.shape), display.squeeze(0).numpy())
            handles.append(module.register_forward_hook(save))

        for level, module in enumerate(model.backbone.encoder):
            attach(f'encoder_{level}', module)
        if model.name == 'FullFrequencyUNet':
            attach('bottleneck', model.backbone.pools[-1])
            attach('decoder', model.backbone.decoder[-1])
        if model.name == 'TruncatedFrequencyUNet':
            attach('deepest_skip_summary', model.backbone.feature_pools[-1])
        if hasattr(model.temporal, 'layers'):
            attach('mamba_ssm', model.temporal.layers[0][0]['ssm'])
            attach('mamba_residual', model.temporal)
        try:
            batch = data[block]['features'][None].cuda()
            first = model(batch).argmax(-1).cpu().numpy()[0]
        finally:
            for handle in handles:
                handle.remove()
        second = model(data[block + 1]['features'][None].cuda()).argmax(-1).cpu().numpy()[0]
        path = Path(out) / f'{name}.npz'
        np.savez_compressed(path, mel=features[region], labels=labels[region], mask=mask[region],
                            prediction=np.concatenate([first, second]), **{k: v[1] for k, v in activations.items()})
        manifest[name] = dict(item=data.records[index]['item'], start_frame=start, frames=CLIP,
                              version='di', selection_score=score, file=path.name,
                              shapes={k: v[0] for k, v in activations.items()})
    atomic_json_save(manifest, Path(out) / 'examples.json')
