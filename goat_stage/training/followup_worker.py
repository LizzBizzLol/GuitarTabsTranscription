"""Registered WSL jobs for transfer, matched controls and position disambiguation."""
import argparse
from itertools import islice
import math
import os
from pathlib import Path
import time

# gpu_worker sets the deterministic cuBLAS environment before CUDA starts.
from .gpu_worker import digest, local, read, tensor_digest
from . import engine
from .artifact_io import atomic_json_save
from .core import MaskedTabLoss, SequenceBlocks
from .e2e_model import CORE, COUNTS, EPOCHS, WINDOW, counts, metric, summarize
from .e2e_worker import Job, loader
from .followup_model import PositionLoss, common_hash, diagnostic, diagnostic_result, make_model

import numpy as np
import psutil
import torch
from torch.utils.data import Subset


class FollowupJob(Job):
    def __init__(self, out, request):
        self.out, self.request = out, request
        self.started = time.monotonic()
        self.last_progress = self.peak_ram = 0
        self.process = psutil.Process()
        self.model_name, self.kind, self.seed = (request[k] for k in ('model', 'kind', 'seed'))
        self.size = request['batch_size']
        if self.size != 16 or self.seed not in (42, 43, 44):
            raise ValueError('Invalid follow-up batch size or seed')
        self.identity = dict(manifest_sha256=request['manifest_sha256'], model=self.model_name,
                             seed=self.seed, batch_size=self.size, kind=self.kind,
                             torch=str(torch.__version__), cuda=torch.version.cuda,
                             device=torch.cuda.get_device_name(), backend='official_reference_graphs',
                             registration_sha256=request['registration_sha256'], fold=request['fold'])
        self.goat = request['mode'] == 'diagnostic'
        manifest = Path(local(request['manifest']))
        if digest(manifest) != request['manifest_sha256']:
            raise ValueError('Manifest changed')
        records = read(manifest)['records']
        if request['mode'] == 'evaluate':
            registry = Path(local(request['registry']))
            if digest(registry) != request['registry_sha256']:
                raise ValueError('Test registry changed')
            self.registry = read(registry)
            if (self.registry['registration_sha256'] != request['registration_sha256'] or
                    self.registry['fold'] != request['fold'] or
                    len(self.registry['fits']) != {'transfer':12, 'controls':12, 'position':3}[self.registry['series']]):
                raise ValueError('Test requires a complete registered cohort')
        roles = ('val',) if self.goat else ('train', 'val', 'test') if request['mode'] == 'evaluate' else ('train', 'val')
        self.data = {}
        for role in roles:
            rows = [{**r, **{key: local(r[key]) for key in ('features', 'labels', 'mask')}}
                    for r in records if r['split'] == role]
            for row in rows:
                for key in ('features', 'labels', 'mask'):
                    if digest(row[key]) != row[key + '_sha256']:
                        raise ValueError('Sealed input changed: ' + row[key])
            self.data[role] = SequenceBlocks(rows, WINDOW, CORE, mmap_limit=2 * 2**30 // len(roles))
        self.criterion = MaskedTabLoss().cuda()
        self.info = {}

    def model(self):
        return make_model(self.model_name, self.kind, self.seed)

    def fit(self):
        model = self.model()
        initial = dict(common_sha256=common_hash(model, self.kind),
                       model_sha256=tensor_digest(model))
        del model
        result = super().fit()
        return dict(result, **initial)

    @torch.no_grad()
    def evaluate(self, model, role, limit=None, diagnostic_metrics=False):
        model.eval()
        data = self.data[role]
        totals = np.zeros((len(data.records), len(COUNTS)), np.int64)
        breakdown = np.zeros((len(data.records), 3, 3), np.int64)
        losses = []
        for step, batch in enumerate(islice(loader(data, self.size), limit), 1):
            if self.stopping():
                raise InterruptedError('Stopped during validation or evaluation')
            logits = model(batch['features'].cuda())
            losses.append(float(self.criterion(logits, batch['labels'].cuda(), batch['mask'].cuda())))
            prediction = logits.argmax(-1).cpu().numpy()
            ids = batch['item'].numpy()
            labels, mask, actual = (batch[k].numpy() for k in ('labels', 'mask', 'target_ids'))
            for index in np.unique(ids):
                selected = ids == index
                args = (prediction[selected], labels[selected], mask[selected], actual[selected] >= 0)
                totals[index] += counts(*args)
                if diagnostic_metrics:
                    breakdown[index] += diagnostic(*args)
            self.progress(f'Evaluate {role}', completed=min(step * self.size, len(data)), total=len(data), unit='blocks')
        if self.goat:
            summary = summarize(data.records, totals)
        else:
            versions = [dict(item=r['item'], version=r['version'], group=r['group'], **metric(t))
                        for r, t in zip(data.records, totals)]
            keys = ('tab_f1', 'pitch_f1', 'tdr', 'exact_match')
            macro = {}
            for key in keys:
                available = [row[key] for row in versions if row[key] is not None]
                macro[key] = float(np.mean(available)) if available else None
            summary = dict(score=macro['tab_f1'], macro=macro, versions=versions, pooled=metric(totals.sum(0)),
                           items={r['item']: {key:r[key] for key in keys} for r in versions})
        if diagnostic_metrics:
            for row, values in zip(summary['versions'], breakdown):
                row['position_diagnostic'] = diagnostic_result(values)
            summary['position_diagnostic'] = diagnostic_result(breakdown.sum(0))
        return dict(loss=float(np.mean(losses)), **summary)

    def pilot(self):
        self.progress('CUDA exact resume probe', force=True)
        self.resume_probe()
        model = self.model().cuda().train()
        optimizer = self.optimizer(model)
        criterion = engine.MaskedTabLoss().cuda()
        train = self.data['train']
        indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(42))[:72*self.size].tolist()
        subset = Subset(train, indices)
        start = time.monotonic()
        for step, batch in enumerate(loader(subset, self.size), 1):
            if self.stopping():
                raise InterruptedError('Stopped during pilot')
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch['features'].cuda()), batch['labels'].cuda(), batch['mask'].cuda())
            loss.backward()
            optimizer.step()
            if step == 8:
                torch.cuda.synchronize()
                start = time.monotonic()
            self.progress('Pilot Train', completed=step, total=72, unit='batches')
        torch.cuda.synchronize()
        train_seconds = (time.monotonic() - start) / 64
        tail = len(train) % self.size
        if tail:
            batch = next(iter(loader(Subset(train, indices[:tail]), tail)))
            optimizer.zero_grad(set_to_none=True)
            criterion(model(batch['features'].cuda()), batch['labels'].cuda(), batch['mask'].cuda()).backward()
            optimizer.step()
            torch.cuda.synchronize()
        start = time.monotonic()
        self.evaluate(model, 'val', limit=64, diagnostic_metrics=True)
        eval_seconds = (time.monotonic() - start) / 64
        blocks = [math.ceil(sum(math.ceil(r['frames'] / CORE) for r in read(local(self.request['manifest']))['records']
                                if r['split'] == role) / self.size) for role in ('train','val','test')]
        return dict(complete=True, exact_cuda_resume=True, train_batch_seconds=train_seconds,
                    eval_batch_seconds=eval_seconds, batches=blocks,
                    fit_seconds=EPOCHS*(blocks[0]*train_seconds+blocks[1]*eval_seconds)+35,
                    evaluation_seconds=sum(blocks)*eval_seconds+20)

    def load_registered(self, path, sha):
        path = Path(local(path))
        if digest(path) != sha:
            raise ValueError('Checkpoint changed')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if self.goat:
            prior_identity = dict(self.identity)
            prior_identity.pop('fold')
            prior_identity['registration_sha256'] = self.request['prior_registration_sha256']
            if saved['identity'] != prior_identity:
                raise ValueError('Original GOAT checkpoint identity changed')
        elif saved['identity'] != self.identity:
            raise ValueError('Follow-up checkpoint identity changed')
        model = self.model().cuda()
        model.load_state_dict(saved['model'])
        return model

    def sealed_evaluation(self):
        fit = self.registry['fits'][self.request['fit_id']]
        model = self.load_registered(fit['best_path'], fit['best_sha256'])
        results = {role: self.evaluate(model, role, diagnostic_metrics=role != 'train')
                   for role in ('train', 'val', 'test')}
        if self.seed == 42:
            from .guitarset_e2e_examples import capture
            capture(self.out, model, self.data['test'])
        return dict(complete=True, metrics=results, registry_sha256=self.request['registry_sha256'])

    def goat_diagnostic(self):
        model = self.load_registered(self.request['best_path'], self.request['best_sha256'])
        return dict(complete=True, metrics=self.evaluate(model, 'val', diagnostic_metrics=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    request = read(out/'request.json')
    atomic_json_save(dict(pid=os.getpid()), out/'worker_identity.json')
    job = FollowupJob(out, request)
    torch.cuda.reset_peak_memory_stats()
    mode = request['mode']
    if job.kind == 'position' and mode in ('pilot', 'fit'):
        # The worker is isolated. Keep validation on the original Tab loss.
        engine.MaskedTabLoss = PositionLoss
    try:
        result = {'pilot':job.pilot, 'fit':job.fit, 'evaluate':job.sealed_evaluation,
                  'diagnostic':job.goat_diagnostic}[mode]()
    finally:
        for dataset in job.data.values():
            dataset.close()
    atomic_json_save(dict(result, elapsed_seconds=time.monotonic()-job.started,
                          peak_ram_bytes=job.peak_ram, peak_vram_bytes=torch.cuda.max_memory_reserved()),
                     out/'report.json')


if __name__ == '__main__':
    main()
