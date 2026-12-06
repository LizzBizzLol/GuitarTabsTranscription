"""Deterministic GuitarSet worker for the registered width and scale series."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import time

from .gpu_worker import digest, local, read, seed_all
from .artifact_io import atomic_json_save
from .core import MaskedTabLoss, SequenceBlocks
from .e2e_worker import Job, loader
from .followup_worker import FollowupJob
from .width_scales_model import GuitarSetWidthScales
from .width_scales_protocol import BATCHES, CORE, FITS, MODEL, ROLES, WINDOW, fit_key

import psutil
import torch


class WidthScalesJob(FollowupJob):
    def __init__(self, out, request):
        self.out, self.request = out, request
        self.started = time.monotonic()
        self.last_progress = self.peak_ram = 0
        self.process = psutil.Process()
        self.fold, self.width, self.scale, self.seed = (request[k] for k in ('fold', 'width', 'scale', 'seed'))
        self.size = request['batch_size']
        self.model_name = MODEL
        self.kind = f'w{self.width}_{self.scale}'
        self.goat = False
        self.info = {}
        mode = request['mode']
        if (self.size not in BATCHES or (self.fold, self.width, self.scale, self.seed) not in FITS
                or request['fit_id'] != fit_key(self.fold, self.width, self.scale, self.seed)):
            raise ValueError('Unregistered task')
        registration = self.verified('registration')
        pin_manifest = registration['manifests'][str(self.fold)]
        for path, expected in registration['code'].items():
            if digest(local(path)) != expected:
                raise ValueError('Registered code changed: ' + path)
        if request['manifest_sha256'] != pin_manifest['sha256'] or request['manifest'] != pin_manifest['path']:
            raise ValueError('Fold manifest identity changed')
        manifest = self.verified('manifest')
        if manifest['fold'] != self.fold:
            raise ValueError('Incorrect fold manifest')
        if mode in ('fit', 'evaluate'):
            approval = self.verified('admission')
            if not approval['admitted'] or approval['batch_size'] != self.size or approval['registration_sha256'] != request['registration_sha256']:
                raise ValueError('No admission for this configuration')
            if self.width == 1792:
                stage = self.verified('wide_admission')
                if not stage['admitted'] or stage['admission_sha256'] != request['admission_sha256']:
                    raise ValueError('No admission for the full-width stage')
        if mode == 'evaluate':
            self.registry = self.verified('registry')
            self.check_registry()
        roles = ROLES if mode == 'evaluate' else ROLES[:2]
        self.data = {}
        for role in roles:
            rows = [{**row, **{k: local(row[k]) for k in ('features', 'labels', 'mask')}}
                    for row in manifest['records'] if row['split'] == role]
            for row in rows:
                for field in ('features', 'labels', 'mask'):
                    if digest(row[field]) != row[field + '_sha256']:
                        raise ValueError('Sealed fold input changed: ' + row[field])
            self.data[role] = SequenceBlocks(rows, WINDOW, CORE, mmap_limit=2 * 2**30 // len(roles))
        torch_version = str(torch.__version__)
        mamba_version = version('mamba-ssm')
        if torch_version != registration['env']['torch'] or mamba_version != registration['env']['mamba_ssm']:
            raise ValueError('Registered runtime changed')
        self.identity = dict(registration_sha256=request['registration_sha256'],
                             manifest_sha256=request['manifest_sha256'], fold=self.fold, model=MODEL,
                             kind=self.kind, width=self.width, scale=self.scale, seed=self.seed, batch_size=self.size,
                             torch=torch_version, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                             mamba=mamba_version, backend='official_reference_unbind')
        self.criterion = MaskedTabLoss().cuda()

    def verified(self, field):
        path = Path(local(self.request[field]))
        if digest(path) != self.request[field + '_sha256']:
            raise ValueError('Registered artifact changed: ' + str(path))
        return read(path)

    def check_registry(self):
        request = self.request
        if (set(self.registry['fits']) != {fit_key(*item) for item in FITS}
                or self.registry['registration_sha256'] != request['registration_sha256']
                or self.registry['admission_sha256'] != request['admission_sha256']):
            raise ValueError('Test requires all 60 registered fits')
        fit = self.registry['fits'][request['fit_id']]
        if (fit['fold'], fit['width'], fit['scale'], fit['seed']) != (self.fold, self.width, self.scale, self.seed):
            raise ValueError('Evaluation and fit identity differ')
        for field in ('report', 'best_path', 'last_path'):
            sha_key = field.replace('_path', '') + '_sha256'
            if digest(local(fit[field])) != fit[sha_key]:
                raise ValueError('Test fit artifact changed: ' + fit[field])

    def model(self):
        seed_all(self.seed)
        return GuitarSetWidthScales(self.width, self.scale)

    def fit(self):
        return Job.fit(self)

    def sealed_evaluation(self):
        fit = self.registry['fits'][self.request['fit_id']]
        model = self.load_registered(fit['best_path'], fit['best_sha256'])
        results = {role: self.evaluate(model, role) for role in ROLES}
        if self.seed == 42:
            from .guitarset_e2e_examples import capture
            capture(self.out, model, self.data['test'])
        return dict(complete=True, metrics=results, registry_sha256=self.request['registry_sha256'])

    def pilot(self):
        self.progress('CUDA forward and gradients', force=True)
        model = self.model().cuda().train()
        optimizer = self.optimizer(model)
        batch = next(iter(loader(self.data['train'], self.size)))
        x, labels, mask = (batch[name].cuda() for name in ('features', 'labels', 'mask'))
        observed = []
        handles = [module.register_forward_pre_hook(lambda _, args: observed.append(list(args[0].shape)))
                   for module in (model.forward_mamba, model.reverse_mamba)]
        try:
            logits = model(x)
        finally:
            for handle in handles:
                handle.remove()
        if observed != [[self.size, WINDOW, self.width]] * 2 or logits.shape != (self.size, CORE, 6, 26):
            raise ValueError('Mamba or GuitarSet output shape changed')
        self.criterion(logits, labels, mask).backward()
        names = ('backbone.encoder', 'backbone.heads', 'forward_mamba', 'reverse_mamba')
        if self.width == 128:
            names += ('project_in', 'project_out')
        parameters = dict(model.named_parameters())
        if any(not p.requires_grad or p.grad is None or not torch.isfinite(p.grad).all().item() for p in parameters.values()):
            raise ValueError('Missing or nonfinite gradient')
        witnesses = {name: [(key, p.detach().flatten()[:4096].clone()) for key, p in parameters.items()
                            if key.startswith(name)] for name in names}
        optimizer.step()
        for name, saved in witnesses.items():
            if not any(not torch.equal(parameters[key].detach().flatten()[:4096], value) for key, value in saved):
                raise ValueError('No optimizer update for ' + name)
        count = sum(p.numel() for p in parameters.values())
        del witnesses, parameters, x, logits, labels, mask, optimizer, model
        torch.cuda.empty_cache()
        result = Job.pilot(self)
        return dict(result, available=True, parameters=count, mamba_input_shapes=observed,
                    gradient_components=list(names))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    request = read(out/'request.json')
    atomic_json_save(dict(pid=os.getpid()), out/'worker_identity.json')
    job = WidthScalesJob(out, request)
    torch.cuda.reset_peak_memory_stats()
    try:
        result = {'pilot': job.pilot, 'fit': job.fit, 'evaluate': job.sealed_evaluation}[request['mode']]()
    except torch.cuda.OutOfMemoryError as error:
        if request['mode'] != 'pilot':
            raise
        result = dict(complete=True, available=False, reason=str(error))
    finally:
        for dataset in job.data.values():
            dataset.close()
    atomic_json_save(dict(result, elapsed_seconds=time.monotonic()-job.started,
                          peak_ram_bytes=job.peak_ram, peak_vram_bytes=torch.cuda.max_memory_reserved(),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated()), out/'report.json')


if __name__ == '__main__':
    main()
