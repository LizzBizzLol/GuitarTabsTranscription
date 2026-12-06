import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from goat_stage.training.shared_status_reader import read_json_shared


class SharedStatusReaderTest(unittest.TestCase):
    def test_transient_drvfs_rename_gap_retried(self):
        with patch('goat_stage.training.shared_status_reader.read_bytes_shared',
                   side_effect=[FileNotFoundError(), b'{"step": 15000}']):
            with patch('goat_stage.training.shared_status_reader.time.sleep'):
                self.assertEqual(read_json_shared('unused'), {'step': 15000})

    def test_transient_permission_retried(self):
        with patch('goat_stage.training.shared_status_reader.read_bytes_shared',
                   side_effect=[PermissionError(), b'{"step": 15000}']) as reader:
            with patch('goat_stage.training.shared_status_reader.time.sleep'):
                self.assertEqual(read_json_shared('unused'), {'step': 15000})
        self.assertEqual(reader.call_count, 2)

    def test_persistent_permission_is_not_hidden(self):
        with patch('goat_stage.training.shared_status_reader.read_bytes_shared', side_effect=PermissionError()) as reader:
            with patch('goat_stage.training.shared_status_reader.time.sleep'):
                with self.assertRaises(PermissionError):
                    read_json_shared('unused')
        self.assertEqual(reader.call_count, 20)

    def test_invalid_content_is_not_hidden(self):
        with patch('goat_stage.training.shared_status_reader.read_bytes_shared', return_value=b'{'):
            with self.assertRaises(json.JSONDecodeError):
                read_json_shared('unused')

    def test_real_windows_shared_handle_reads_and_closes(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / 'status.json'
            p.write_text('{"step":15000}', encoding='utf-8')
            self.assertEqual(read_json_shared(p), {'step': 15000})
            replacement = Path(root) / 'next.json'
            replacement.write_text('{"step":15001}', encoding='utf-8')
            os.replace(replacement, p)
            self.assertEqual(read_json_shared(p), {'step': 15001})
