import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torchaudio

from audio_utils import atomic_json_save, atomic_torch_save
from dataset import GuitarDataset, feature_cache_path, prepare_track
from process_monitor import Monitor
from profile_workflow import VARIANTS, execute_jobs, memory_sample, optimization_accepted, validate_worker_job
from train_utils import ResumableBatchSampler, train_model
from test_infrastructure import ToyModel, jam


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache = self.root / 'features'
        self.records = []
        for i in range(3):
            audio = self.root / f'{i}.wav'
            annotation = self.root / f'{i}.jams'
            torchaudio.save(str(audio), torch.randn(1, 2048) * .01, 16000)
            annotation.write_text(json.dumps(jam()), encoding='utf-8')
            self.records.append(prepare_track(audio, annotation, f'group{i}', self.root / f'{i}.pt', self.cache))

    def tearDown(self):
        self.temp.cleanup()

    def test_equivalence_signature_and_budget(self):
        original = GuitarDataset(self.records, self.cache)
        selected = GuitarDataset(self.records, self.cache, lru_size=64, lru_bytes=20000, reuse_validation=True)
        self.assertEqual(original.checkpoint_signature, selected.checkpoint_signature)
        order = list(ResumableBatchSampler(len(original), 4, 42, 0))
        for batch in order * 2:
            for index in batch:
                a, b = original[index], selected[index]
                for x, y in zip(a, b):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
                self.assertLessEqual(selected._mapped_bytes, 20000)
        self.assertGreater(selected.stats['evictions'], 0)
        self.assertLess(selected.stats['full_feature_checks'], selected.stats['misses'])
        selected.assert_unchanged()
        self.assertFalse(selected._lru)
        self.assertFalse(selected._feature_validation)
        oversized = GuitarDataset(self.records, self.cache, lru_bytes=1)
        oversized[0]
        self.assertEqual(oversized._mapped_bytes, 0)
        self.assertFalse(oversized._lru)

    def test_changes_are_rejected_even_on_lru_hit(self):
        for kind in ('annotation', 'features', 'labels', 'audio'):
            data = GuitarDataset(self.records, self.cache, reuse_validation=True)
            data[0]
            paths = {'annotation': self.root / '0.jams', 'features': feature_cache_path(self.records[0].audio_path, self.cache, data.config),
                     'labels': Path(self.records[0].labels_path), 'audio': Path(self.records[0].audio_path)}
            path = paths[kind]
            stat = path.stat()
            # Windows forbids truncating a mapped tensor; changing its identity
            # exercises the same guard without invalidating a live mapping.
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
            with self.assertRaises(ValueError):
                data[0]
            with self.assertRaises(ValueError):
                data.assert_unchanged()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    def test_optimized_cpu_resume(self):
        def dataset(validation=False):
            return GuitarDataset(self.records[2:] if validation else self.records[:2], self.cache, **VARIANTS['validated'])
        def create():
            torch.manual_seed(42)
            model = ToyModel()
            return model, torch.optim.Adam(model.parameters(), lr=.001)
        direct, opt = create()
        train_model(direct, opt, dataset(), dataset(True), num_epochs=1, batch_size=4,
                    checkpoint_dir=self.root / 'direct', seed=42, device='cpu')
        resumed, other = create()
        train_model(resumed, other, dataset(), dataset(True), num_epochs=1, batch_size=4,
                    checkpoint_dir=self.root / 'resume', seed=42, device='cpu', should_stop=lambda: True)
        train_model(resumed, other, dataset(), dataset(True), num_epochs=1, batch_size=4,
                    checkpoint_dir=self.root / 'resume', seed=42, device='cpu')
        for a, b in zip(direct.parameters(), resumed.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        def equal(a, b):
            if isinstance(a, torch.Tensor):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            elif isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    equal(a[key], b[key])
            elif isinstance(a, (list, tuple)):
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    equal(x, y)
            else:
                self.assertEqual(a, b)
        equal(opt.state_dict(), other.state_dict())
        direct_saved = torch.load(self.root / 'direct' / 'last_checkpoint.pt', weights_only=True)
        resumed_saved = torch.load(self.root / 'resume' / 'last_checkpoint.pt', weights_only=True)
        equal(direct_saved['history'], resumed_saved['history'])

    def test_selection_and_parent_guard(self):
        baseline = dict(signature='same', full=dict(seconds=100, peak_ram_bytes=100, initial_hash='i', final_hash='f'))
        candidate = copy.deepcopy(baseline)
        candidate['full']['seconds'] = 80
        self.assertTrue(optimization_accepted(baseline, candidate))
        candidate['full']['final_hash'] = 'changed'
        self.assertFalse(optimization_accepted(baseline, candidate))
        parent = self.root / 'diagnostics' / 'attempt'
        path = parent / 'job.json'
        atomic_json_save(dict(config={'root': str(self.root)}, parent_pid=123), path)
        atomic_json_save(dict(command='queue', pid=123), self.root / 'workflow_locks' / 'exclusive.lock')
        with self.assertRaisesRegex(ValueError, 'profile parent'):
            validate_worker_job(path)
        self.assertGreater(memory_sample()['ram_bytes'], 0)

    def test_failed_pair_stops_and_joins_peer(self):
        from unittest.mock import Mock
        first, second = Mock(), Mock()
        first.poll.return_value = 1
        first.returncode = 1
        second.poll.side_effect = [None, None, 0, 0, 0]
        second.returncode = 0
        config = dict(root=str(self.root), device='cpu')
        with Monitor(self.root / 'monitors' / 'profile' / 'all', 'profile') as monitor, \
             patch('profile_workflow.subprocess.Popen', side_effect=[first, second]), \
             patch('profile_workflow.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'pair failed'):
                execute_jobs(config, monitor, self.root / 'diagnostics' / 'attempt',
                             [('TabCNNBaseline', 'baseline', False), ('FullFrequencyUNet', 'baseline', False)], concurrent=True)
        first.wait.assert_called_once()
        second.wait.assert_called_once()
        self.assertTrue((self.root / 'diagnostics' / 'attempt' / '1_FullFrequencyUNet_baseline' / 'stop.request').exists())

    def test_child_claim_cannot_be_reused(self):
        folder = self.root / 'diagnostics' / 'attempt' / 'child'
        path = folder / 'job.json'
        atomic_json_save(dict(config={'root': str(self.root), 'dataset_runtime': VARIANTS['validated']},
                              parent_pid=os.getpid(), model='TabCNNBaseline', variant='validated',
                              result_path=str(folder / 'result.json'),
                              monitor_directory=str(self.root / 'monitors' / 'profile' / 'child')), path)
        atomic_json_save(dict(command='profile', pid=os.getpid()), self.root / 'workflow_locks' / 'exclusive.lock')
        self.assertEqual(validate_worker_job(path)['parent_pid'], os.getpid())
        with self.assertRaises(FileExistsError):
            validate_worker_job(path)
