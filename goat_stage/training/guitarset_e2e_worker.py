"""Run the same end-to-end training loop against the sealed GuitarSet fold."""
import argparse
from itertools import islice
import os
from pathlib import Path
import time

from .artifact_io import atomic_json_save
from .core import MaskedTabLoss, SequenceBlocks
from .e2e_model import CORE, COUNTS, WINDOW, counts, metric
from .e2e_worker import Job, loader
from .gpu_worker import digest, local, read

import numpy as np
import psutil
import torch


class GuitarSetJob(Job):
    def __init__(self, out, request):
        self.out, self.request = out, request
        self.started = time.monotonic()
        self.last_progress = self.peak_ram = 0
        self.process = psutil.Process()
        manifest = Path(local(request['manifest']))
        if digest(manifest) != request['manifest_sha256']:
            raise ValueError('GuitarSet manifest changed')
        self.model_name, self.seed = request['model'], request['seed']
        self.size, self.kind = request['batch_size'], request['kind']
        self.identity = dict(manifest_sha256=request['manifest_sha256'], model=self.model_name,
                             seed=self.seed, batch_size=self.size, kind=self.kind,
                             torch=str(torch.__version__), cuda=torch.version.cuda,
                             device=torch.cuda.get_device_name(), backend='official_reference_graphs',
                             registration_sha256=request['registration_sha256'])
        roles = ('train', 'val')
        if request['mode'] == 'evaluate':
            registry = Path(local(request['registry']))
            if digest(registry) != request['registry_sha256'] or len(read(registry)['fits']) != 18:
                raise ValueError('GuitarSet Test closed until all 18 fits are registered')
            roles += ('test',)
        records = read(manifest)['records']
        self.data = {}
        for role in roles:
            rows = [{**r, **{key: local(r[key]) for key in ('features', 'labels', 'mask')}}
                    for r in records if r['split'] == role]
            if len(rows) != {'train': 238, 'val': 60, 'test': 59}[role]:
                raise ValueError('Unexpected GuitarSet fold size')
            for row in rows:
                for key in ('features', 'labels', 'mask'):
                    if digest(row[key]) != row[key + '_sha256']:
                        raise ValueError('Sealed GuitarSet cache changed: ' + row[key])
            self.data[role] = SequenceBlocks(rows, WINDOW, CORE, mmap_limit=2 * 2**30 // len(roles))
        self.criterion = MaskedTabLoss().cuda()
        self.info = {}

    @torch.no_grad()
    def evaluate(self, model, role, limit=None):
        model.eval()
        data = self.data[role]
        totals = np.zeros((len(data.records), len(COUNTS)), np.int64)
        losses = []
        for step, batch in enumerate(islice(loader(data, self.size), limit), 1):
            if self.stopping():
                raise InterruptedError('Stopped during GuitarSet evaluation')
            logits = model(batch['features'].cuda())
            losses.append(float(self.criterion(logits, batch['labels'].cuda(), batch['mask'].cuda())))
            prediction = logits.argmax(-1).cpu().numpy()
            ids = batch['item'].numpy()
            labels, mask, actual = (batch[k].numpy() for k in ('labels', 'mask', 'target_ids'))
            for idx in np.unique(ids):
                selected = ids == idx
                totals[idx] += counts(prediction[selected], labels[selected], mask[selected], actual[selected] >= 0)
            self.progress(f'Evaluate {role}', completed=min(step * self.size, len(data)), total=len(data), unit='blocks')
        versions = [dict(item=r['item'], version=r['version'], group=r['group'], **metric(t))
                    for r, t in zip(data.records, totals)]
        keys = ('tab_f1', 'pitch_f1', 'tdr', 'exact_match')
        macro = {}
        for key in keys:
            available = [row[key] for row in versions if row[key] is not None]
            macro[key] = float(np.mean(available)) if available else None
        return dict(score=macro['tab_f1'], loss=float(np.mean(losses)), macro=macro,
                    items={r['item']: {key: r[key] for key in keys} for r in versions},
                    versions=versions, pooled=metric(totals.sum(axis=0)))

    def sealed_evaluation(self):
        # Use the same checkpoint identity checks without the GOAT-specific example exporter.
        registry = read(local(self.request['registry']))
        fit = registry['fits'][self.request['fit_id']]
        path = Path(local(fit['best_path']))
        if digest(path) != fit['best_sha256']:
            raise ValueError('GuitarSet checkpoint changed')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['identity'] != self.identity:
            raise ValueError('GuitarSet checkpoint identity changed')
        model = self.model().cuda()
        model.load_state_dict(saved['model'])
        results = {role: self.evaluate(model, role) for role in ('train', 'val', 'test')}
        if self.seed == 42:
            from .guitarset_e2e_examples import capture
            capture(self.out, model, self.data['test'])
        return dict(complete=True, metrics=results, registry_sha256=self.request['registry_sha256'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    request = read(out / 'request.json')
    atomic_json_save(dict(pid=os.getpid()), out / 'worker_identity.json')
    job = GuitarSetJob(out, request)
    torch.cuda.reset_peak_memory_stats()
    try:
        result = {'pilot': job.pilot, 'fit': job.fit, 'evaluate': job.sealed_evaluation}[request['mode']]()
    except torch.cuda.OutOfMemoryError as error:
        if request['mode'] != 'pilot':
            raise
        result = dict(complete=False, oom=True, error=str(error))
    finally:
        for dataset in job.data.values():
            dataset.close()
    atomic_json_save(dict(result, elapsed_seconds=time.monotonic() - job.started,
                          peak_ram_bytes=job.peak_ram, peak_vram_bytes=torch.cuda.max_memory_reserved()),
                     out / 'report.json')


if __name__ == '__main__':
    main()
