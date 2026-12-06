"""End-to-end GOAT architectures and masked frame metrics."""
from collections import defaultdict

import numpy as np
import torch
from torch import nn

import models

NAMES = ('TabCNNBaseline', 'FullFrequencyUNet', 'TruncatedFrequencyUNet')
WINDOW, CORE = 33, 17
SEEDS = (42, 43, 44)
EPOCHS = 5
TUNING = np.array([64, 59, 55, 50, 45, 40])


class BidirectionalResidual(nn.Module):
    def __init__(self, width, mamba):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128))
        self.layers = nn.ModuleList(nn.ModuleList(
            nn.ModuleDict({'norm': nn.LayerNorm(128), 'ssm': mamba(
                d_model=128, d_state=16, d_conv=4, expand=2)})
            for _ in range(2)) for _ in range(2))
        self.dropout = nn.Dropout(.1)
        self.project = nn.Linear(256, width)

    def forward(self, features):
        shape = features.shape
        frames = features.flatten(1).reshape(-1, WINDOW, self.project.out_features)
        adapted = self.adapter(frames)
        directions = []
        for direction, layers in enumerate(self.layers):
            state = adapted.flip(1) if direction else adapted
            for layer in layers:
                state = state + self.dropout(layer['ssm'](layer['norm'](state)))
            directions.append(state.flip(1) if direction else state)
        return features + self.project(torch.cat(directions, dim=-1)).reshape(shape)


class EndToEnd(nn.Module):
    def __init__(self, name, mamba=None):
        super().__init__()
        self.backbone = getattr(models, name)()
        self.name = name
        width = {'TabCNNBaseline': 128 * 128, 'FullFrequencyUNet': 128 * 32,
                 'TruncatedFrequencyUNet': 128 * 64}[name]
        self.temporal = BidirectionalResidual(width, mamba) if mamba else nn.Identity()

    def forward(self, features):
        batch = features.shape[0]
        x = features.reshape(batch * WINDOW, 1, 256)
        model = self.backbone
        if self.name == 'TabCNNBaseline':
            for block in model.encoder:
                x = block(x)
            x = self.temporal(x)
            logits = torch.stack([head(model.flatten(x)) for head in model.heads], dim=1)
        else:
            x, skips = model._encode(x)
            if self.name == 'FullFrequencyUNet':
                x = self.temporal(x)
                for up, block, skip in zip(model.upsamples, model.decoder, reversed(skips)):
                    x = block(torch.cat((up(x), skip), dim=1))
                logits = model._head(model.flatten(x))
            else:
                skips[-1] = self.temporal(skips[-1])
                x = torch.cat([model.flatten(pool(skip)) for pool, skip in zip(model.feature_pools, skips)], dim=1)
                logits = model._head(x)
        left = (WINDOW - CORE) // 2
        return logits.flip(1).reshape(batch, WINDOW, 6, 26)[:, left:left + CORE]


COUNTS = ('tab_tp', 'tab_pred', 'tab_true', 'pitch_tp', 'pitch_pred', 'pitch_true',
          'exact', 'fully_known', 'known', 'possible')


def counts(prediction, target, mask, actual):
    """Same-frame matching, with one-to-one matching for pitches repeated in unison."""
    prediction, target, mask = (x[actual] for x in (prediction, target, mask))
    pred_active, true_active = mask & (prediction < 25), mask & (target < 25)
    matches = pred_active & true_active & (prediction == target)
    pred_pitch = np.where(pred_active, prediction + TUNING, -1)
    true_pitch = np.where(true_active, target + TUNING, -1)
    # Greedy matching is exact for equality and there are at most six notes per frame.
    pitch_tp = 0
    for string in range(6):
        candidates = (pred_pitch[:, string, None] == true_pitch) & (pred_pitch[:, string, None] >= 0)
        rows = np.flatnonzero(candidates.any(axis=1))
        true_pitch[rows, candidates[rows].argmax(axis=1)] = -1
        pitch_tp += len(rows)
    fully_known = mask.all(axis=1)
    return np.array([matches.sum(), pred_active.sum(), true_active.sum(), pitch_tp,
                     pred_active.sum(), true_active.sum(),
                     ((prediction == target).all(axis=1) & fully_known).sum(),
                     fully_known.sum(), mask.sum(), mask.size], dtype=np.int64)


def metric(totals):
    tp, pred, truth, ptp, ppred, ptruth, exact, fully_known, known, possible = map(int, totals)
    def ratio(n, d):
        return n / d if d else None
    return dict(tab_f1=ratio(2 * tp, pred + truth), pitch_f1=ratio(2 * ptp, ppred + ptruth),
                tdr=ratio(tp, ptp), exact_match=ratio(exact, fully_known),
                coverage=ratio(known, possible), counts=dict(zip(COUNTS, map(int, totals))))


def summarize(records, totals):
    versions = [dict(item=r['item'], version=r['version'], group=r['group'], **metric(t))
                for r, t in zip(records, totals)]
    by_item = defaultdict(list)
    for version in versions:
        by_item[version['item']].append(version)
    if any(len(rows) != 6 for rows in by_item.values()):
        raise ValueError('Expected six versions of every GOAT performance')
    items = {}
    macro = {}
    for key in ('tab_f1', 'pitch_f1', 'tdr', 'exact_match'):
        for item, rows in by_item.items():
            available = [row[key] for row in rows if row[key] is not None]
            items.setdefault(item, {})[key] = float(np.mean(available)) if available else None
        available = [row[key] for row in items.values() if row[key] is not None]
        macro[key] = float(np.mean(available)) if available else None
    return dict(score=macro['tab_f1'], macro=macro, items=items, versions=versions,
                pooled=metric(totals.sum(axis=0)))
