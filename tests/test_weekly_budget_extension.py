import tempfile
from pathlib import Path
import unittest
from audio_utils import atomic_json_save
from weekly_budget_extension import register_extension,extension_forecast,LIMIT

class BudgetExtensionTests(unittest.TestCase):
    def fixture(self,folder):
        atomic_json_save(dict(limit_seconds=108000,used_seconds=1824.418,active=False),folder/'gpu_budget.json')
        for name in ('identity.json','dev_final_evaluate/report.json','guitarset_transfer_complete/report.json','guitarset_cv_pilot/report.json'):
            path=folder/name;path.parent.mkdir(parents=True,exist_ok=True);atomic_json_save(dict(complete=True),path)
    def test_explicit_carry_preserves_old_receipts_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder)
            originals={p:p.read_bytes() for p in folder.rglob('*.json')}
            receipt,budget=register_extension(folder)
            self.assertEqual(budget.limit,LIMIT);self.assertEqual(budget.used,1824.418)
            for p,data in originals.items():self.assertEqual(p.read_bytes(),data)
            budget.used+=100;budget.tick()
            _,again=register_extension(folder);self.assertEqual(again.used,1924.418)
            data=__import__('json').loads((folder/'gpu_budget_45h.json').read_text());data['used_seconds']=0
            atomic_json_save(data,folder/'gpu_budget_45h.json')
            with self.assertRaisesRegex(ValueError,'carry/reset'):register_extension(folder)
    def test_modified_old_registration_and_budget_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder);register_extension(folder)
            atomic_json_save(dict(complete=False),folder/'dev_final_evaluate/report.json')
            with self.assertRaisesRegex(ValueError,'identity'):register_extension(folder)
    def test_forecast_uses42h_threshold_with_carried_usage(self):
        self.assertTrue(extension_forecast(dict(forecast_seconds=37.7*3600),.6*3600)['fits_budget'])
        self.assertFalse(extension_forecast(dict(forecast_seconds=42*3600),1)['fits_budget'])
