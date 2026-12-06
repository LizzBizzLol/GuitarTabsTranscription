import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from audio_utils import atomic_json_save, file_identity
from inspect_source import inspect
from process_monitor import Monitor


class SourceCatalogTests(unittest.TestCase):
    def test_catalog_budget_without_full_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / 'verification.json'
            atomic_json_save({'tracks': [{'audio': {'path': 'one.flac'}, 'frames': 10}]}, report)
            config = dict(root=str(root), reserve_gib=100, chunks=[
                dict(id='prepared', enabled=True, verification=str(report), manifest=str(root / 'absent.json')),
                dict(id='luthier_pick_part1', enabled=False, source=dict(
                    unpacked_bytes=20, feature_cache_budget_bytes=30, temp_budget_bytes=40))])
            chunk = dict(id='next', source=dict(official_page='https://example.test', expected_name='next.zip'))
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, 'w') as archive:
                archive.writestr('one.flac', b'abc')
            buffer.seek(0)
            with patch('inspect_source.resolve_public_box', return_value=(
                    dict(name='next.zip', size=123, sha1='hash'), 'https://example.test/file', {})), \
                 patch('inspect_source.RemoteZipReader', return_value=buffer):
                with Monitor(root / 'monitor', 'source_catalog') as monitor:
                    result = inspect(config, chunk, monitor)
            self.assertEqual(result['unpacked_bytes'], 3)
            self.assertEqual(result['flac_files'], 1)
            self.assertEqual(result['pending_preparation_bytes'], 10 * 1072)
            self.assertTrue((root / 'sources' / 'next' / 'catalog.json').exists())
            self.assertEqual(result['required_budget_bytes'], 10 * 1072 + 90 + 123 + 3 + 158 * 2**30)
            archive_path = root / 'acoustic.zip'
            archive_path.write_bytes(b'fixture')
            acoustic_report = root / 'acoustic_verification.json'
            atomic_json_save(dict(complete=True, archive=file_identity(archive_path),
                                  tracks=[dict(frames=100)]), acoustic_report)
            config['chunks'][1]['verification'] = str(acoustic_report)
            with patch('inspect_source.resolve_public_box', return_value=(
                    dict(name='next.zip', size=123, sha1='hash'), 'https://example.test/file', {})), \
                 patch('inspect_source.RemoteZipReader', return_value=io.BytesIO(buffer.getvalue())):
                with Monitor(root / 'monitor', 'source_budget') as monitor:
                    measured = inspect(config, chunk, monitor, verified_budget=True)
            self.assertEqual(measured['acoustic_frames'], 100)
            self.assertEqual(measured['acoustic_remaining_budget_bytes'], 112560 + 40)
            self.assertTrue((root / 'sources' / 'next' / 'verified_budget.json').exists())

    def test_wrong_file_name_stops_before_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            chunk = dict(source=dict(official_page='https://example.test', expected_name='planned.zip'))
            with patch('inspect_source.resolve_public_box', return_value=(
                    dict(name='wrong.zip'), 'https://example.test', {})), \
                 patch('inspect_source.RemoteZipReader') as reader:
                with self.assertRaisesRegex(ValueError, 'archive name'):
                    with Monitor(Path(directory) / 'monitor', 'source_catalog') as monitor:
                        inspect({}, chunk, monitor)
                reader.assert_not_called()
