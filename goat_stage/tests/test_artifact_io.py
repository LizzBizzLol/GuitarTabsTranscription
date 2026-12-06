import unittest
from unittest.mock import patch
from goat_stage.training.artifact_io import atomic_json_save


class ArtifactIOTest(unittest.TestCase):
    def test_transient_drvfs_permission_retried(self):
        with patch('goat_stage.training.artifact_io._save', side_effect=[PermissionError(), None]) as save:
            with patch('goat_stage.training.artifact_io.time.sleep'):
                atomic_json_save({'step': 1}, 'unused')
        self.assertEqual(save.call_count, 2)

    def test_persistent_permission_propagated(self):
        with patch('goat_stage.training.artifact_io._save', side_effect=PermissionError()) as save:
            with patch('goat_stage.training.artifact_io.time.sleep'):
                with self.assertRaises(PermissionError):
                    atomic_json_save({}, 'unused')
        self.assertEqual(save.call_count, 20)
