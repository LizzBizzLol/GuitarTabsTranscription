from pathlib import Path
import tempfile
import unittest
from audio_utils import atomic_json_save
from process_monitor import Monitor
from weekly_extension_resume import ResumeQueue
from weekly_protocol import POLICY

class ExtensionRuntimeTests(unittest.TestCase):
    def test_resume_restores_manifests_and_binds_runtime_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'weekly/real_audio_fixture';folder.mkdir(parents=True)
            config=dict(root=str(root),gpu_limit_hours=30,reserve_gib=100,protocol=POLICY)
            identity=dict(config=config,code={},checkpoints={},source_manifests={})
            atomic_json_save(identity,folder/'identity.json')
            atomic_json_save(dict(used_seconds=2000,limit_seconds=108000,active=False),folder/'gpu_budget.json')
            for name in ('dev_final_evaluate/report.json','guitarset_transfer_complete/report.json','guitarset_cv_pilot/report.json'):
                path=folder/name;path.parent.mkdir();atomic_json_save(dict(complete=True),path)
            with Monitor(root/'monitor','fixture') as monitor:
                q=ResumeQueue(config,monitor,'real_audio_fixture')
                self.assertEqual(q.gs_manifest,root/'guitarset/prepared_precision_v2/manifest.json')
                self.assertEqual(q.dev_manifest,root/'dev/prepared/manifest.json')
                self.assertEqual(q.budget.used,2000);self.assertEqual(q.budget.limit,162000)
                q.guard();self.assertTrue((folder/'extension45_runtime_v2.json').exists())
