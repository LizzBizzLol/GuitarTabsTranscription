import copy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from audio_utils import atomic_json_save
from benchmark_workflow import IndexedDataset, choose_loader, digest, guard_job, select_indices, train_step, worker, run_job
from dataset import GuitarDataset
from packed_dataset import BatchedDataset, PackedDataset, prepare_packed
from process_monitor import Monitor
import test_profile_workflow as fixtures
from test_infrastructure import ToyModel
from train_utils import GuitarTabLoss
from experiment_runner import seed_all


class BenchmarkTests(unittest.TestCase):
    setUp = fixtures.ProfileTests.setUp
    tearDown = fixtures.ProfileTests.tearDown

    def source(self, context=1):
        return GuitarDataset(self.records, self.cache, context_frames=context, lru_size=64,
                             lru_bytes=2 * 2**30, reuse_validation=True)

    def test_batch_order_duplicates_context_and_gradients(self):
        for context in (1, 2, 3):
            source = self.source(context)
            indices = [len(source) - 1, 0, 0, 8, 9, 2]
            expected = [source[i] for i in indices]
            actual = BatchedDataset(source).__getitems__(indices)
            BatchedDataset(source).assert_unchanged()
            for a, b in zip(expected, actual):
                for x, y in zip(a, b):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            with self.assertRaises(IndexError):
                source.get_batch([len(source)])
        source = self.source()
        a, b = ToyModel(), ToyModel()
        b.load_state_dict(a.state_dict())
        batch1 = tuple(torch.stack([source[i][j] for i in indices]) for j in (0, 1))
        examples = source.get_batch(indices)
        batch2 = tuple(torch.stack([item[j] for item in examples]) for j in (0, 1))
        for model, batch in ((a, batch1), (b, batch2)):
            seed_all(42)
            GuitarTabLoss()(model(batch[0]), batch[1]).backward()
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_packed_boundaries_budget_and_corruption(self):
        source = self.source()
        folder = self.root / 'packed'
        with Monitor(self.root / 'pack_monitor', 'packing') as monitor:
            path = prepare_packed(source, folder, monitor, reserve_gib=0, shard_bytes=1072 * 5)
        packed = PackedDataset(source, path, max_bytes=1072 * 10)
        indices = [0, 4, 5, 8, 9, len(source) - 1, 5]
        for a, b in zip([source[i] for i in indices], packed.__getitems__(indices)):
            for x, y in zip(a, b):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
        self.assertLessEqual(packed.mapped, 1072 * 10)
        self.assertGreater(packed.stats['evictions'], 0)
        packed.close()
        item = packed.manifest['shards'][0]
        bad = folder / item['features']['name']
        bad.write_bytes(bad.read_bytes() + b'broken')
        with self.assertRaises(ValueError):
            PackedDataset(source, path)

    def test_packing_resume_and_source_change(self):
        source = self.source()
        folder = self.root / 'resume_packed'
        stop = [False]
        with self.assertRaises(InterruptedError):
            with Monitor(self.root / 'stopped_pack', 'packing') as monitor:
                event = monitor.event
                def done(message, **fields):
                    event(message, **fields)
                    if message == 'shard_complete':
                        stop[0] = True
                monitor.event = done
                monitor.stopping = lambda: stop[0]
                prepare_packed(source, folder, monitor, reserve_gib=0, shard_bytes=1072 * 5)
        receipt = folder / '00000.json'
        timestamp = receipt.stat().st_mtime_ns
        self.assertFalse((folder / 'manifest.json').exists())
        with Monitor(self.root / 'continued_pack', 'packing') as monitor:
            path = prepare_packed(source, folder, monitor, reserve_gib=0, shard_bytes=1072 * 5)
        self.assertEqual(receipt.stat().st_mtime_ns, timestamp)
        packed = PackedDataset(source, path)
        annotation = self.root / '0.jams'
        stat = annotation.stat()
        os.utime(annotation, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
        with self.assertRaises(ValueError):
            packed[0]
        with self.assertRaises(ValueError):
            packed.assert_unchanged()
        os.utime(annotation, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        packed.close()

    def test_disk_refusal_and_sampler(self):
        source = self.source()
        with patch('packed_dataset.require_space', side_effect=OSError('Insufficient disk')):
            with self.assertRaises(OSError):
                with Monitor(self.root / 'disk', 'packing') as monitor:
                    prepare_packed(source, self.root / 'no_space', monitor)
        self.assertEqual(select_indices(100, 30), select_indices(100, 30))
        with self.assertRaises(ValueError):
            select_indices(10, 30)
        indexed = IndexedDataset(source, [5, 0, 5])
        for a, b in zip(indexed.__getitems__([2, 0, 1]), [source[5], source[5], source[0]]):
            torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)

    def test_selection_rejects_mismatch(self):
        ref = [dict(state='completed', signature='s', initial_hash='i', examples_hash='e', final_hash='f',
                    optimizer_hash='o', peak_ram_bytes=100, seconds=100, model='fixture')]
        candidate = copy.deepcopy(ref); candidate[0]['seconds'] = 80
        self.assertEqual(choose_loader({'validated': ref, 'batched': candidate}), 'batched')
        candidate[0]['optimizer_hash'] = 'wrong'
        with self.assertRaises(ValueError):
            choose_loader({'validated': ref, 'batched': candidate})

    def test_cpu_scaler_and_state_roundtrip(self):
        model = ToyModel()
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        scaler = torch.amp.GradScaler('cpu', enabled=False)
        x = torch.randn(4, 1, 256); y = torch.full((4, 6), 25, dtype=torch.long)
        loss, skipped = train_step(model, opt, GuitarTabLoss(), (x, y), 'cpu', scaler)
        self.assertTrue(loss > 0); self.assertEqual(skipped, 0)
        restored = torch.amp.GradScaler('cpu', enabled=False)
        restored.load_state_dict(scaler.state_dict())
        self.assertEqual(scaler.state_dict(), restored.state_dict())
        if torch.cuda.is_available():
            active = torch.amp.GradScaler('cuda')
            active.scale(torch.ones((), device='cuda', requires_grad=True))
            other = torch.amp.GradScaler('cuda')
            other.load_state_dict(active.state_dict())
            self.assertEqual(active.state_dict(), other.state_dict())

    def test_job_guard_rejects_non_parent(self):
        folder = self.root / 'benchmarks' / 'run' / 'job'
        path = folder / 'job.json'
        atomic_json_save(dict(config={'root': str(self.root)}, parent_pid=os.getpid()), path)
        atomic_json_save(dict(command='profile', pid=os.getpid()), self.root / 'workflow_locks' / 'exclusive.lock')
        with self.assertRaisesRegex(ValueError, 'benchmark parent'):
            guard_job(path)

    def test_full_worker_equivalence_on_temporary_data(self):
        sources = {s: GuitarDataset(self.records[:2] if s == 'train' else self.records[2:], self.cache,
                                   lru_size=64, lru_bytes=2 * 2**30, reuse_validation=True)
                   for s in ('train', 'val')}
        from packed_dataset import source_identities
        base = dict(config=dict(root=str(self.root), device='cpu', chunks=[{}]), task='measure', model='TabCNNBaseline',
                    source_signature=sources['train'].checkpoint_signature,
                    identities_digest=digest({s: source_identities(d) for s, d in sources.items()}),
                    packed_root=str(self.root / 'packed'), batch_size=256, amp=False,
                    train_indices=[i % len(sources['train']) for i in range(20480)],
                    val_indices=[i % len(sources['val']) for i in range(64)])
        results = []
        with patch('benchmark_workflow.chunk_datasets', return_value=sources), \
             patch('benchmark_workflow.models.TabCNNBaseline', ToyModel):
            for variant in ('validated', 'batched'):
                path = self.root / variant
                path.mkdir()
                with Monitor(path / 'monitor', 'benchmark_worker') as monitor:
                    results.append(worker(dict(base, variant=variant, result_path=str(path / 'result.json')), monitor))
        for key in ('examples_hash', 'initial_hash', 'final_hash', 'optimizer_hash', 'validation'):
            self.assertEqual(results[0][key], results[1][key])

    def test_completed_receipt_reuse_and_corruption(self):
        from unittest.mock import Mock
        folder = self.root / 'benchmarks' / 'fixture' / 'job'
        job = dict(config={'root': str(self.root)})
        child = Mock(); child.poll.return_value = 0; child.returncode = 0
        value = dict(state='completed', seconds=1)
        def launch(*args, **kwargs):
            atomic_json_save(value, folder / 'result.json')
            return child
        with Monitor(self.root / 'monitor', 'benchmark') as monitor, patch('benchmark_workflow.subprocess.Popen', side_effect=launch) as process:
            self.assertEqual(run_job(job, folder, monitor), value)
            self.assertEqual(run_job(job, folder, monitor), value)
            self.assertEqual(process.call_count, 1)
            atomic_json_save(dict(state='completed', seconds=2), folder / 'result.json')
            with self.assertRaisesRegex(ValueError, 'result changed'):
                run_job(job, folder, monitor)

    def test_batched_cpu_step_resume(self):
        from train_utils import _rng_state, _restore_rng
        from audio_utils import atomic_torch_save
        source = BatchedDataset(self.source())
        examples = source.__getitems__([0, 5, 0, 12])
        batch = tuple(torch.stack([item[j] for item in examples]) for j in (0, 1))
        seed_all(42)
        model = ToyModel(); optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        scaler = torch.amp.GradScaler('cpu', enabled=False)
        train_step(model, optimizer, GuitarTabLoss(), batch, 'cpu', scaler)
        path = self.root / 'diagnostic_step.pt'
        atomic_torch_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                               rng=_rng_state(), scaler=scaler.state_dict()), path)
        train_step(model, optimizer, GuitarTabLoss(), batch, 'cpu', scaler)
        resumed = ToyModel(); other = torch.optim.Adam(resumed.parameters(), lr=.001)
        saved = torch.load(path, weights_only=True, map_location='cpu')
        resumed.load_state_dict(saved['model']); other.load_state_dict(saved['optimizer'])
        restored_scaler = torch.amp.GradScaler('cpu', enabled=False)
        restored_scaler.load_state_dict(saved['scaler']); _restore_rng(saved['rng'])
        train_step(resumed, other, GuitarTabLoss(), batch, 'cpu', restored_scaler)
        self.assertEqual(digest(model.state_dict()), digest(resumed.state_dict()))
        self.assertEqual(digest(optimizer.state_dict()), digest(other.state_dict()))
