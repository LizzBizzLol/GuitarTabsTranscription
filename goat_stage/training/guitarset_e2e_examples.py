"""Use label-selected GuitarSet clips with four consecutive prediction blocks."""
from pathlib import Path

import numpy as np
import torch

from .artifact_io import atomic_json_save
from .e2e_model import CORE, TUNING

CLIP = 4 * CORE


def select(data):
    choices = {}
    offset = 0
    for index, row in enumerate(data.records):
        _, labels, mask = data.arrays(index)
        active = mask & (labels < 25)
        notes = active.sum(-1)
        pitch = labels.astype(int) + TUNING
        frets = pitch[..., None] - TUNING
        ambiguous = ((frets >= 0) & (frets < 25)).sum(-1) > 1
        onset = active[1:] & (~active[:-1] | (labels[1:] != labels[:-1]))
        for start in range(0, len(labels) - CLIP + 1, CORE):
            region = slice(start, start + CLIP)
            candidates = dict(simple=(notes[region] == 1).sum(), polyphonic=(notes[region] >= 2).sum(),
                              ambiguous=(active[region] & ambiguous[region]).sum(), transitions=onset[region].sum())
            for tag, score in candidates.items():
                if score > choices.get(tag, (0,))[0]:
                    choices[tag] = (int(score), index, start, offset + start // CORE)
        offset += (row['frames'] + CORE - 1) // CORE
    return choices


@torch.no_grad()
def capture(out, model, data):
    model.eval()
    manifest = {}
    for name, (score, index, start, block) in select(data).items():
        features, labels, mask = data.arrays(index)
        region = slice(start, start + CLIP)
        activations = {}
        handles = []

        def attach(tag, module):
            def save(_, inputs, output):
                value = output.detach().float().cpu()
                display = value if tag == 'mamba_ssm' else value.mean(1)
                activations[tag] = (list(value.shape), display.squeeze(0).numpy())
            handles.append(module.register_forward_hook(save))

        for i, module in enumerate(model.backbone.encoder):
            attach(f'encoder_{i}', module)
        if model.name == 'FullFrequencyUNet':
            attach('bottleneck', model.backbone.pools[-1])
            attach('decoder', model.backbone.decoder[-1])
        if model.name == 'TruncatedFrequencyUNet':
            attach('deepest_skip_summary', model.backbone.feature_pools[-1])
        if hasattr(model.temporal, 'layers'):
            attach('mamba_ssm', model.temporal.layers[0][0]['ssm'])
            attach('mamba_residual', model.temporal)
        try:
            first = model(data[block]['features'][None].cuda()).argmax(-1).cpu().numpy()[0]
        finally:
            for handle in handles:
                handle.remove()
        remaining = torch.stack([data[block + i]['features'] for i in range(1, CLIP // CORE)])
        others = model(remaining.cuda()).argmax(-1).cpu().numpy().reshape(-1, 6)
        path = Path(out) / f'{name}.npz'
        np.savez_compressed(path, mel=features[region], labels=labels[region], mask=mask[region],
                            prediction=np.concatenate([first, others]), **{k: v[1] for k, v in activations.items()})
        manifest[name] = dict(item=data.records[index]['item'], start_frame=start, frames=CLIP, version='mono_mic',
                              selection_score=score, file=path.name,
                              shapes={k: v[0] for k, v in activations.items()})
    atomic_json_save(manifest, Path(out) / 'examples.json')
