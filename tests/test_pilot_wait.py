import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audio_utils import atomic_json_save
from pilot_when_ready import DEPENDENCIES, readiness


class PilotWaitTests(unittest.TestCase):
    def test_dependencies_and_other_data_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshots = []
            for task, chunk in DEPENDENCIES:
                parent = root / 'monitors' / task / chunk
                atomic_json_save(dict(state='completed'), parent / 'status.json')
                snapshots.append(dict(directory=str(parent), kind=task, state='completed'))
            with patch('pilot_when_ready.statuses', return_value=snapshots):
                self.assertEqual(readiness(root), (2, True))
            snapshots.append(dict(directory=str(root / 'other'), kind='download', state='running'))
            with patch('pilot_when_ready.statuses', return_value=snapshots):
                self.assertEqual(readiness(root), (2, False))
            snapshots[0]['state'] = 'error'
            snapshots[0]['error'] = 'Process disappeared'
            with patch('pilot_when_ready.statuses', return_value=snapshots):
                with self.assertRaisesRegex(ValueError, 'Process disappeared'):
                    readiness(root)
