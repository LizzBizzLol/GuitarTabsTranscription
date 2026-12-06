import tempfile
import unittest
from pathlib import Path

from audio_utils import atomic_json_save
from audit_splits import audit
from dataset import split_for_group
from process_monitor import Monitor


class SplitAuditTests(unittest.TestCase):
    def test_shared_groups_partial_manifest_and_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = dict(root=str(root), seed=42, group_aliases={'duplicate': 'song'}, chunks=[])
            for name in ('first', 'second'):
                report = root / name / 'verification.json'
                manifest = root / name / 'manifest.json'
                atomic_json_save(dict(complete=True, tracks=[dict(
                    group_id='duplicate', audio={'path': name + '.flac'})]), report)
                atomic_json_save(dict(complete=True, suggested_group_aliases={'duplicate': 'song'}),
                                 root / 'reviews' / name / 'rejections.json')
                atomic_json_save(dict(complete=False, records=[dict(audio_path=name + '.flac',
                    group_id='song', split=split_for_group('song'))]), manifest)
                config['chunks'].append(dict(id=name, enabled=True,
                    verification=str(report), manifest=str(manifest)))
            with Monitor(root / 'monitor', 'split_audit') as monitor:
                result = audit(config, monitor)
            self.assertEqual(result['canonical_groups'], 1)
            self.assertEqual(result['leakage_groups'], 0)
            self.assertFalse(result['chunks'][0]['manifest_complete_snapshot'])
            atomic_json_save(dict(complete=False, records=[dict(audio_path='second.flac',
                group_id='song', split='invalid')]), root / 'second' / 'manifest.json')
            with self.assertRaisesRegex(ValueError, 'Manifest split mismatch'):
                with Monitor(root / 'monitor', 'split_audit') as monitor:
                    audit(config, monitor)
            config['group_aliases'] = {}
            with self.assertRaisesRegex(ValueError, 'Unresolved duplicate'):
                with Monitor(root / 'monitor', 'split_audit') as monitor:
                    audit(config, monitor)
