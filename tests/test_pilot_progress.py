import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiment_runner import pilot, train_stage
from process_monitor import Monitor


class PilotProgressTests(unittest.TestCase):
    def test_parent_stop_reaches_model(self):
        with tempfile.TemporaryDirectory() as directory:
            config = dict(root=directory, chunks=[dict(id='fixture')])
            def interrupted(*args, **kwargs):
                self.assertTrue(args[5].stopping())
                raise InterruptedError('requested')
            with Monitor(Path(directory) / 'monitor', 'pilot') as parent:
                parent.stopping = lambda: True
                with patch('experiment_runner.chunk_datasets', return_value={'train': [], 'val': []}), \
                     patch('experiment_runner.PilotDataset', side_effect=lambda data, *args: data), \
                     patch('experiment_runner.train_stage', side_effect=interrupted) as train:
                    with self.assertRaises(InterruptedError):
                        pilot(config, parent)
                    self.assertEqual(train.call_count, 1)

    def test_completed_resume_keeps_full_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            config = dict(root=directory, seed=42, device='cpu', epochs=1)
            chunk = dict(id='fixture')
            data = dict(train=[0] * 5, val=[0])
            with patch('experiment_runner.train_model', return_value=[dict(validation={'active_f1': .5})]):
                with Monitor(Path(directory) / 'monitor', 'pilot') as monitor:
                    for _ in range(2):
                        train_stage(config, chunk, 'TruncatedFrequencyUNet', data, None,
                                    monitor, batch_size=2, pilot=True, trial=1)
                        self.assertEqual(monitor.state['completed'], 3)
                        self.assertEqual(monitor.state['total'], 3)
                        self.assertEqual(monitor.state['validation']['active_f1'], .5)
