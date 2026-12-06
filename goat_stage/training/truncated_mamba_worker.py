"""GuitarSet fold 01 jobs for the post-pooling Truncated U-Net Mamba."""
import argparse
import os
from pathlib import Path
import time

from .gpu_worker import digest, local, read, seed_all
from .artifact_io import atomic_json_save
from .core import MaskedTabLoss, SequenceBlocks
from .e2e_model import CORE, SEEDS, WINDOW, EndToEnd
from .e2e_worker import Job, loader
from .followup_worker import FollowupJob
from .graph_backend import graph_mamba_class
from .truncated_unet_mamba import TruncatedUNetMamba

import psutil
import torch
from torch import nn

NAME = 'TruncatedFrequencyUNet'
KINDS = ('pointwise', 'mamba', 'combined')
BATCHES = (16, 8, 4, 2, 1)


class FixedBatchNorm(EndToEnd):
    def train(self, mode=True):
        super().train(mode)
        for layer in self.backbone.encoder.modules():
            if isinstance(layer, nn.BatchNorm1d):
                layer.eval()
        return self


class GuitarSetCombined(TruncatedUNetMamba):
    name = NAME
    temporal = None

    def forward(self, features):
        if features.ndim != 3 or features.shape[1:] != (WINDOW, self.backbone.n_mels):
            raise ValueError('Expected GuitarSet blocks [B, 33, 256]')
        logits = super().forward(features.unsqueeze(2))
        left = (WINDOW - CORE) // 2
        return logits.flip(2)[:, left:left + CORE]


class FoldJob(FollowupJob):
    def __init__(self, out, request):
        self.out, self.request = out, request
        self.started = time.monotonic()
        self.last_progress = self.peak_ram = 0
        self.process = psutil.Process()
        self.kind, self.seed, self.size = (request[k] for k in ('kind', 'seed', 'batch_size'))
        self.model_name = NAME
        self.goat = False
        self.info = {}
        mode = request['mode']
        if (self.size not in BATCHES or self.seed not in SEEDS or self.kind not in KINDS
                or request['model'] != NAME or request['fold'] != 1):
            raise ValueError('Unregistered fold, model, seed or batch')
        registration = Path(local(request['registration']))
        if digest(registration) != request['registration_sha256']:
            raise ValueError('Experiment registration changed')
        registered = read(registration)
        for path, expected in registered['code'].items():
            if digest(local(path)) != expected:
                raise ValueError('Registered code changed: ' + path)
        manifest = Path(local(request['manifest']))
        if digest(manifest) != request['manifest_sha256'] or registered['manifest_sha256'] != request['manifest_sha256']:
            raise ValueError('Fold manifest changed')
        if mode in ('fit', 'evaluate'):
            admission = Path(local(request['admission']))
            if digest(admission) != request['admission_sha256']:
                raise ValueError('Admission digest changed')
            approved = read(admission)
            if (not approved['admitted'] or approved['batch_size'] != self.size
                    or approved['registration_sha256'] != request['registration_sha256']):
                raise ValueError('No admission for this fit')
        if mode == 'evaluate':
            self.check_registry()
        roles = ('train', 'val', 'test') if mode == 'evaluate' else ('train', 'val')
        self.data = {}
        self.split_rows = read(manifest)['records']
        for role in roles:
            rows = [{**row, **{key: local(row[key]) for key in ('features', 'labels', 'mask')}}
                    for row in self.split_rows if row['split'] == role]
            if len(rows) != {'train': 237, 'val': 60, 'test': 60}[role]:
                raise ValueError('Unexpected split size')
            for row in rows:
                for key in ('features', 'labels', 'mask'):
                    if digest(row[key]) != row[key + '_sha256']:
                        raise ValueError('Sealed fold input changed: ' + row[key])
            self.data[role] = SequenceBlocks(rows, WINDOW, CORE, mmap_limit=2 * 2**30 // len(roles))
        mamba_version = registered['env']['mamba_ssm']
        from importlib.metadata import version
        if str(torch.__version__) != registered['env']['torch'] or version('mamba-ssm') != mamba_version:
            raise ValueError('Registered runtime changed')
        self.identity = dict(manifest_sha256=request['manifest_sha256'], model=NAME,
                             seed=self.seed, batch_size=self.size, kind=self.kind,
                             torch=str(torch.__version__), cuda=torch.version.cuda,
                             device=torch.cuda.get_device_name(), mamba=mamba_version,
                             registration_sha256=request['registration_sha256'], fold=1)
        self.criterion = MaskedTabLoss().cuda()

    def check_registry(self):
        request = self.request
        path = Path(local(request['registry']))
        if digest(path) != request['registry_sha256']:
            raise ValueError('Test registry changed')
        self.registry = read(path)
        fits = self.registry['fits']
        if (set(fits) != {f'{kind}_{seed}' for kind in KINDS for seed in SEEDS}
                or self.registry['registration_sha256'] != request['registration_sha256']
                or self.registry['admission_sha256'] != request['admission_sha256']
                or self.registry['fold'] != 1 or request['fit_id'] != f'{self.kind}_{self.seed}'):
            raise ValueError('Test requires all nine registered fits')
        for fit in fits.values():
            for field in ('report', 'best', 'last'):
                target = Path(local(fit[field]))
                if digest(target) != fit[field + '_sha256']:
                    raise ValueError('Registered fit changed: ' + str(target))

    def model(self):
        seed_all(self.seed)
        if self.kind == 'combined':
            return GuitarSetCombined()
        mamba = graph_mamba_class() if self.kind == 'mamba' else None
        return FixedBatchNorm(NAME, mamba)

    def fit(self):
        return Job.fit(self)

    def sealed_evaluation(self):
        fit = self.registry['fits'][self.request['fit_id']]
        model = self.load_registered(fit['best'], fit['best_sha256'])
        results = {role: self.evaluate(model, role) for role in ('train', 'val', 'test')}
        if self.seed == 42:
            from .guitarset_e2e_examples import capture
            capture(self.out, model, self.data['test'])
        return dict(complete=True, metrics=results, registry_sha256=self.request['registry_sha256'])

    def pilot(self):
        self.progress('Pilot input verified', force=True)
        model = self.model().cuda().train()
        optimizer = self.optimizer(model)
        batch = next(iter(loader(self.data['train'], self.size)))
        x, labels, mask = (batch[key].cuda() for key in ('features', 'labels', 'mask'))
        prefixes = {'combined': ('backbone.encoder.', 'backbone.heads.', 'forward_mamba.', 'reverse_mamba.'),
                    'mamba': ('backbone.encoder.', 'backbone.heads.', 'temporal.'),
                    'pointwise': ('backbone.encoder.', 'backbone.heads.')}[self.kind]
        params = dict(model.named_parameters())
        witnesses = {prefix: {k: p.detach().reshape(-1)[:4096].clone() for k, p in params.items()
                              if k.startswith(prefix)} for prefix in prefixes}
        expected_shape = [self.size, WINDOW, 1792]
        observed = []
        hooks = []
        if self.kind == 'combined':
            hooks = [layer.register_forward_pre_hook(lambda _, args: observed.append(list(args[0].shape)))
                     for layer in (model.forward_mamba, model.reverse_mamba)]
        try:
            logits = model(x)
        finally:
            for hook in hooks:
                hook.remove()
        if self.kind == 'combined' and observed != [expected_shape, expected_shape]:
            raise ValueError('Combined Mamba did not receive 33 frames in both directions')
        if logits.shape != (self.size, CORE, 6, 26):
            raise ValueError('Invalid GuitarSet logits')
        self.criterion(logits, labels, mask).backward()
        for k, param in params.items():
            if not param.requires_grad or param.grad is None or not torch.isfinite(param.grad).all().item():
                raise ValueError('Missing or nonfinite gradient: ' + k)
        optimizer.step()
        for prefix, initial in witnesses.items():
            if not any(not torch.equal(value, params[k].detach().reshape(-1)[:4096])
                       for k, value in initial.items()):
                raise ValueError('No optimizer update for ' + prefix)
        parameters = sum(p.numel() for p in params.values())
        del optimizer, model, logits, x, labels, mask, params, param, witnesses
        torch.cuda.empty_cache()
        result = Job.pilot(self)
        return dict(result, available=True, parameters=parameters, mamba_input_shapes=observed,
                    gradient_components=list(prefixes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    request = read(out/'request.json')
    atomic_json_save(dict(pid=os.getpid()), out/'worker_identity.json')
    job = FoldJob(out, request)
    torch.cuda.reset_peak_memory_stats()
    try:
        mode = request['mode']
        result = {'pilot': job.pilot, 'fit': job.fit, 'evaluate': job.sealed_evaluation}[mode]()
    except torch.cuda.OutOfMemoryError as error:
        if request['mode'] != 'pilot':
            raise
        result = dict(complete=True, available=False, reason=str(error))
    finally:
        for data in job.data.values():
            data.close()
    atomic_json_save(dict(result, elapsed_seconds=time.monotonic()-job.started,
                          peak_ram_bytes=job.peak_ram, peak_vram_bytes=torch.cuda.max_memory_reserved(),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated()), out/'report.json')


if __name__ == '__main__':
    main()
