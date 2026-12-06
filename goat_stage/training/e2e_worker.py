"""One registered WSL worker for full-network fitting, pilot or sealed evaluation."""
import argparse
import gc
from itertools import islice
import math
import os
from pathlib import Path
import time

from .gpu_worker import digest, finite_tree, local, read, seed_all, tensor_digest
from .artifact_io import atomic_json_save
from .core import MaskedTabLoss, SequenceBlocks, adamw_groups
from .e2e_model import CORE, COUNTS, EPOCHS, WINDOW, EndToEnd, counts, summarize
from .engine import train_epochs
from .graph_backend import graph_mamba_class

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader, Subset


def loader(data, size):
    return DataLoader(data, batch_size=size, num_workers=0,
                      generator=torch.Generator().manual_seed(42000))


class Job:
    def __init__(self, out, request):
        self.out = out
        self.request = request
        self.started = time.monotonic()
        self.last_progress = 0
        self.peak_ram = 0
        self.process = psutil.Process()
        manifest = Path(local(request['manifest']))
        if digest(manifest) != request['manifest_sha256']:
            raise ValueError('GOAT manifest changed')
        roles = ('train', 'val', 'test') if request['mode'] == 'evaluate' else ('train', 'val')
        records = read(manifest)['records']
        self.data = {}
        for role in roles:
            rows = [{**row, **{k: local(row[k]) for k in ('features', 'labels', 'mask')}}
                    for row in records if row['split'] == role]
            if len(rows) != {'train': 216, 'val': 54, 'test': 18}[role]:
                raise ValueError('Unexpected registered split size')
            for row in rows:
                for key in ('features', 'labels', 'mask'):
                    if digest(row[key]) != row[key + '_sha256']:
                        raise ValueError('GOAT cache changed: ' + row[key])
            self.data[role] = SequenceBlocks(rows, WINDOW, CORE, mmap_limit=2 * 2**30 // len(roles))
        self.model_name = request['model']
        self.seed = request['seed']
        self.size = request['batch_size']
        self.kind = request['kind']
        self.criterion = MaskedTabLoss().cuda()
        self.identity = dict(manifest_sha256=request['manifest_sha256'], model=self.model_name,
                             seed=self.seed, batch_size=self.size, kind=self.kind,
                             torch=str(torch.__version__), cuda=torch.version.cuda,
                             device=torch.cuda.get_device_name(), backend='official_reference_graphs',
                             registration_sha256=request['registration_sha256'])
        self.info = {}

    def model(self):
        seed_all(self.seed)
        model = EndToEnd(self.model_name, graph_mamba_class() if self.kind == 'mamba' else None)
        return model

    def optimizer(self, model):
        return torch.optim.AdamW(adamw_groups(model, 0), lr=.0003)

    def stopping(self):
        return (self.out / 'stop.request').exists()

    def progress(self, phase, *, force=False, **fields):
        now = time.monotonic()
        if not force and now - self.last_progress < .75:
            return
        self.last_progress = now
        ram = self.process.memory_info().rss
        self.peak_ram = max(self.peak_ram, ram)
        mapped = sum(data.mapped for data in self.data.values())
        if ram > 6 * 2**30 or mapped > 2 * 2**30:
            raise MemoryError('Worker exceeded registered RAM or mmap limit')
        self.info.update(fields)
        atomic_json_save(dict(self.info, phase=phase, heartbeat=time.time(), seed=self.seed,
                              batch_size=self.size, model=f'{self.model_name} · {self.kind} · seed {self.seed}',
                              ram_bytes=ram, gpu_memory_bytes=torch.cuda.max_memory_reserved(),
                              mapped_bytes=mapped), self.out / 'progress.json')

    @torch.no_grad()
    def evaluate(self, model, role, limit=None):
        model.eval()
        data = self.data[role]
        totals = np.zeros((len(data.records), len(COUNTS)), np.int64)
        losses = []
        iterator = loader(data, self.size)
        for step, batch in enumerate(islice(iterator, limit), 1):
            if self.stopping():
                raise InterruptedError('Stopped during evaluation')
            logits = model(batch['features'].cuda())
            losses.append(float(self.criterion(logits, batch['labels'].cuda(), batch['mask'].cuda())))
            prediction = logits.argmax(-1).cpu().numpy()
            ids = batch['item'].numpy()
            labels, mask, actual = (batch[k].numpy() for k in ('labels', 'mask', 'target_ids'))
            for idx in np.unique(ids):
                selected = ids == idx
                totals[idx] += counts(prediction[selected], labels[selected], mask[selected], actual[selected] >= 0)
            self.progress(f'Evaluate {role}', completed=min(step * self.size, len(data)), total=len(data), unit='blocks')
        return dict(loss=float(np.mean(losses)), **summarize(data.records, totals))

    def resume_probe(self):
        probe = self.out / 'resume_probe'
        uninterrupted = probe / 'continuous' / 'last_checkpoint.pt'
        resumed = probe / 'resumed' / 'last_checkpoint.pt'
        fixture = Subset(self.data['train'], range(2 * self.size))
        for checkpoint in (uninterrupted, resumed):
            checkpoint.parent.mkdir(parents=True, exist_ok=True)

        def run(path, stop_first=False):
            model = self.model().cuda()
            optimizer = self.optimizer(model)
            before = {k: p.detach().clone() for k, p in model.named_parameters()}
            state = {}
            def check(batch):
                state.update(batch)
                if batch['global_step'] == 1:
                    if not all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
                               for p in model.parameters()):
                        raise ValueError('Nonfinite or missing end-to-end gradient')
                    for prefix in ('backbone.', 'temporal.') if self.kind == 'mamba' else ('backbone.',):
                        if not any(not torch.equal(before[k], p) for k, p in model.named_parameters() if k.startswith(prefix)):
                            raise ValueError('No optimizer update for ' + prefix)
            train_epochs(model, optimizer, fixture, identity=self.identity, epochs=1, batch_size=self.size,
                         seed=self.seed, checkpoint=path, on_batch=check,
                         stop=lambda: self.stopping() or (stop_first and state.get('next_batch') == 1))
            del model, optimizer, before
            gc.collect()
            torch.cuda.empty_cache()

        run(uninterrupted)
        run(resumed, True)
        run(resumed)
        a, b = (torch.load(path, map_location='cpu', weights_only=True) for path in (uninterrupted, resumed))
        def identical(x, y):
            if isinstance(x, torch.Tensor):
                return torch.equal(x, y)
            if isinstance(x, dict):
                return x.keys() == y.keys() and all(identical(x[k], y[k]) for k in x)
            if isinstance(x, (list, tuple)):
                return len(x) == len(y) and all(identical(i, j) for i, j in zip(x, y))
            return x == y
        if not identical(a, b) or a['global_step'] != 2:
            raise ValueError('CUDA resume mismatch')
        if self.kind == 'pointwise':
            model = self.model().cuda().eval()
            features = next(iter(loader(fixture, self.size)))['features'].cuda()
            with torch.no_grad():
                expected = model.backbone(features.reshape(-1, 1, 256)).flip(1)
                expected = expected.reshape(-1, WINDOW, 6, 26)[:, 8:25]
                torch.testing.assert_close(model(features), expected, rtol=0, atol=0)
            del model
            torch.cuda.empty_cache()

    def pilot(self):
        self.progress('CUDA resume probe', force=True)
        self.resume_probe()
        train = self.data['train']
        model = self.model().cuda().train()
        optimizer = self.optimizer(model)
        generator = torch.Generator().manual_seed(self.seed)
        indexes = torch.randperm(len(train), generator=generator)[:(54 * self.size)].tolist()
        train_samples = []
        for step, batch in enumerate(loader(Subset(train, indexes), self.size)):
            if self.stopping():
                raise InterruptedError('Stopped during pilot')
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch['features'].cuda())
            loss = self.criterion(logits, batch['labels'].cuda(), batch['mask'].cuda())
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            if step >= 4:
                train_samples.append(time.monotonic() - started)
            self.progress('Pilot Train', completed=step + 1, total=54, unit='batches')
        # Check the smaller terminal batch as well, including graph capture.
        tail = len(train) % self.size
        if tail:
            batch = next(iter(loader(Subset(train, indexes[:tail]), tail)))
            optimizer.zero_grad(set_to_none=True)
            loss = self.criterion(model(batch['features'].cuda()), batch['labels'].cuda(), batch['mask'].cuda())
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
        start = time.monotonic()
        self.evaluate(model, 'val', limit=32)
        val_seconds = time.monotonic() - start
        test_blocks = sum(math.ceil(row['frames'] / CORE) for row in read(local(self.request['manifest']))['records']
                          if row['split'] == 'test')
        train_batches = math.ceil(len(train) / self.size)
        val_batches = math.ceil(len(self.data['val']) / self.size)
        eval_rate = val_seconds / 32
        # Include input audit, graph warmup and periodic checkpoint I/O per fit.
        fit_seconds = EPOCHS * (train_batches * np.quantile(train_samples, .75) + val_batches * eval_rate) + 180
        eval_seconds = (train_batches + val_batches + math.ceil(test_blocks / self.size)) * eval_rate + 180
        return dict(complete=True, exact_cuda_resume=True, fit_seconds=float(fit_seconds),
                    evaluation_seconds=eval_seconds, training_step_p75=float(np.quantile(train_samples, .75)),
                    validation_batch_seconds=eval_rate, train_batches=train_batches, val_batches=val_batches)

    def fit(self):
        model = self.model()
        atomic_json_save(dict(backbone_sha256=tensor_digest(model.backbone),
                              model_sha256=tensor_digest(model)), self.out / 'initialization.json')
        model.cuda()
        optimizer = self.optimizer(model)
        train = self.data['train']
        batches = math.ceil(len(train) / self.size)
        last = self.out / 'last_checkpoint.pt'
        best = self.out / 'best_checkpoint.pt'
        losses = []
        def on_batch(state):
            losses.append((state['epoch'] + 1, state['next_batch'], state['global_step'], state['loss']))
            self.progress('Training', epoch=state['epoch'] + 1, batch=state['next_batch'], unit='blocks',
                          global_step=state['global_step'], total=len(train),
                          completed=min(state['next_batch'] * self.size, len(train)), loss=state['loss'])
        def on_checkpoint(path, step):
            with (self.out / 'training_loss.csv').open('a', encoding='ascii') as stream:
                for row in losses:
                    stream.write(','.join(map(str, row)) + '\n')
            losses.clear()
            self.progress('Checkpoint', last_checkpoint_at=time.time(), checkpoint=path,
                          global_step=step, force=True)
        result = train_epochs(model, optimizer, train, identity=self.identity, epochs=EPOCHS,
                              batch_size=self.size, seed=self.seed, checkpoint=last, on_batch=on_batch,
                              validate=lambda m: self.evaluate(m, 'val'), stop=self.stopping,
                              on_checkpoint=on_checkpoint)
        if result['stopped']:
            raise InterruptedError('Stopped after a committed batch')
        if len(result['history']) != EPOCHS or result['next_batch'] or not best.exists():
            raise ValueError('Fit completion audit failed')
        receipts = {}
        for path in (last, best):
            saved = torch.load(path, map_location='cpu', weights_only=True)
            finite_tree(saved['model'])
            finite_tree(saved['optimizer'])
            if saved['identity'] != self.identity or len(saved['optimizer']['state']) != len(list(model.parameters())):
                raise ValueError('Checkpoint identity or optimizer state incomplete')
            receipts[path.stem] = dict(sha256=digest(path), epoch=saved['epoch'], step=saved['global_step'])
        chosen = max(result['history'], key=lambda row: row['metrics']['score'])
        if chosen['epoch'] != receipts['best_checkpoint']['epoch']:
            raise ValueError('Validation checkpoint selection failed')
        return dict(complete=True, history=result['history'], chosen_epoch=chosen['epoch'],
                    checkpoints=receipts, batches_per_epoch=batches,
                    parameters=sum(p.numel() for p in model.parameters()),
                    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))

    def sealed_evaluation(self):
        registry_path = Path(local(self.request['registry']))
        if digest(registry_path) != self.request['registry_sha256']:
            raise ValueError('Final registry changed')
        registry = read(registry_path)
        if len(registry['fits']) != 18:
            raise ValueError('Test remains closed without all 18 fitted models')
        fit = registry['fits'][self.request['fit_id']]
        path = Path(local(fit['best_path']))
        if digest(path) != fit['best_sha256']:
            raise ValueError('Best checkpoint changed')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['identity'] != self.identity:
            raise ValueError('Checkpoint identity changed')
        model = self.model().cuda()
        model.load_state_dict(saved['model'])
        results = {role: self.evaluate(model, role) for role in ('train', 'val', 'test')}
        if self.seed == 42:
            from .e2e_examples import capture
            capture(self.out, model, self.data['test'])
        return dict(complete=True, metrics=results, registry_sha256=self.request['registry_sha256'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    request = read(out / 'request.json')
    atomic_json_save(dict(pid=os.getpid()), out / 'worker_identity.json')
    job = Job(out, request)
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
    atomic_json_save(dict(result, elapsed_seconds=time.monotonic() - job.started, peak_ram_bytes=job.peak_ram,
                          peak_vram_bytes=torch.cuda.max_memory_reserved()), out / 'report.json')


if __name__ == '__main__':
    main()
