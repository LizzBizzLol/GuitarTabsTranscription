"""Matched architecture controls and position-aware objectives for follow-up fits."""
import numpy as np
import torch
from torch import nn

from .core import MaskedTabLoss
from .e2e_model import EndToEnd, TUNING
from .graph_backend import graph_mamba_class
from .gpu_worker import seed_all, tensor_digest

NAMES = ('FullFrequencyUNet', 'TruncatedFrequencyUNet')
VARIANTS = ('pointwise', 'mamba', 'mlp', 'conv', 'position')
STRATA = ('one_position', 'multiple_positions', 'unison')
LOSS_WEIGHT = .1


class MatchedBlock(nn.Module):
    def __init__(self, width, kernel=None, dilation=1):
        super().__init__()
        self.mix = (nn.Conv1d(128, 128, kernel, dilation=dilation, groups=128,
                              padding=(kernel - 1) * dilation // 2) if kernel else None)
        self.mlp = nn.Sequential(nn.Linear(128, width), nn.GELU(), nn.Linear(width, 128))

    def forward(self, x):
        if self.mix is not None:
            x = self.mix(x.transpose(1, 2)).transpose(1, 2)
        return self.mlp(x)


def make_model(name, kind, seed):
    if name not in NAMES or kind not in VARIANTS:
        raise ValueError('Unregistered follow-up model')
    seed_all(seed)
    model = EndToEnd(name, graph_mamba_class() if kind != 'pointwise' else None)
    if kind in ('mlp', 'conv'):
        with torch.random.fork_rng(devices=[]):
            for direction in model.temporal.layers:
                for i, layer in enumerate(direction):
                    old_size = sum(p.numel() for p in layer['ssm'].parameters())
                    block = MatchedBlock(453) if kind == 'mlp' else MatchedBlock(*((450, 5, 1), (445, 15, 2))[i])
                    if abs(sum(p.numel() for p in block.parameters()) / old_size - 1) > .01:
                        raise ValueError('Control exceeds 1% parameter matching tolerance')
                    layer['ssm'] = block
    return model


def common_hash(model, kind):
    if kind == 'pointwise':
        return tensor_digest(model.backbone)
    common = nn.ModuleDict(dict(backbone=model.backbone, adapter=model.temporal.adapter,
                               project=model.temporal.project,
                               norms=nn.ModuleList([block['norm'] for direction in model.temporal.layers for block in direction])))
    return tensor_digest(common)


class PositionLoss(MaskedTabLoss):
    def __init__(self):
        super().__init__()
        self.register_buffer('tuning', torch.as_tensor(TUNING, dtype=torch.long))
        self.register_buffer('diagonal', torch.eye(6, dtype=torch.bool))

    def position(self, logits, targets, mask):
        y, known = targets.reshape(-1, 6), mask.reshape(-1, 6)
        logp = logits.reshape(-1, 6, 26).log_softmax(-1)
        active = known & (y < 25)
        midi = y + self.tuning
        frets = midi[..., None] - self.tuning
        candidates = known[:, None, :] & (frets >= 0) & (frets < 25)
        multiplicity = ((midi[..., None] == midi[:, None, :]) & active[:, None, :]).sum(-1)
        use = active & (multiplicity == 1) & (candidates.sum(-1) >= 2)
        scores = logp.gather(2, frets.transpose(1, 2).clamp(0, 24)).transpose(1, 2)
        normalizer = scores.masked_fill(~(candidates | self.diagonal), -torch.inf).logsumexp(-1)
        penalty = normalizer - scores.diagonal(dim1=1, dim2=2)
        return (penalty * use).sum() / use.sum().clamp_min(1)

    def forward(self, logits, targets, mask):
        return super().forward(logits, targets, mask) + LOSS_WEIGHT * self.position(logits, targets, mask)


def diagnostic(prediction, target, mask, actual):
    """Counts per reference stratum: references, matching pitches, exact positions."""
    p, y, m = (x[actual] for x in (prediction, target, mask))
    gt = m & (y < 25)
    midi = y + TUNING
    pred_pitch = np.where(m & (p < 25), p + TUNING, -1)
    frets = midi[..., None] - TUNING
    positions = (m[:, None, :] & (frets >= 0) & (frets < 25)).sum(-1)
    unison = (((midi[..., None] == midi[:, None, :]) & gt[:, None, :]).sum(-1) > 1)
    pitch_hits = np.zeros_like(gt)
    for s in range(6):
        matches = gt[:, s, None] & (midi[:, s, None] == pred_pitch)
        rows = np.flatnonzero(matches.any(axis=1))
        pitch_hits[rows, s] = True
        pred_pitch[rows, matches[rows].argmax(axis=1)] = -1
    exact = gt & (p == y)
    return np.array([(select.sum(), (select & pitch_hits).sum(), (select & exact).sum())
                     for select in (gt & ~unison & (positions == 1), gt & ~unison & (positions > 1), gt & unison)],
                    dtype=np.int64)


def diagnostic_result(total):
    return {name: dict(references=int(ref), pitch_matches=int(pitch), exact_positions=int(tab),
                       missed_pitch=int(ref - pitch), right_pitch_wrong_position=int(pitch - tab),
                       tdr=float(tab / pitch) if pitch else None)
            for name, (ref, pitch, tab) in zip(STRATA, total)}
