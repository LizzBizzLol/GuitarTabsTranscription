"""Evidence audit and pinned composition grouping tests."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from test_infrastructure import jam
from experiment_runner import load_config
from review_synthtab import annotation_evidence, composition_fingerprint


class ReviewTests(unittest.TestCase):
    def test_raw_evidence_reports_secondary_issues_without_modifying_source(self):
        value = jam({2: [(960, 480, 25), (960, 960, 3)]},
                    [{"time": 0, "duration": 1200, "value": 120}])
        value["annotations"].insert(0, {"namespace": "note_tab", "sandbox": {
            "string_index": 7, "open_tuning": 35}, "data": []})
        original = copy.deepcopy(value)
        evidence = annotation_evidence(value)
        self.assertEqual(value, original)
        self.assertEqual(len(evidence["strings"]), 7)
        self.assertEqual(len(evidence["unsupported_frets"]), 1)
        self.assertEqual(len(evidence["outside_tempo"]), 2)
        self.assertEqual(len(evidence["conflicts"]), 1)
        self.assertEqual(evidence["tempo_end_tick"], 1200)

    def test_exact_fingerprint_ignores_order_and_metadata_but_not_music(self):
        value = jam({6: [(0, 480, 2), (960, 480, 3)]})
        fingerprint, active = composition_fingerprint(value)
        self.assertTrue(active)
        changed = copy.deepcopy(value)
        changed["annotations"].reverse()
        for a in changed["annotations"]:
            a["data"].reverse()
        changed["file_metadata"] = {"title": "Different filename"}
        self.assertEqual(composition_fingerprint(changed)[0], fingerprint)
        changed["annotations"][0]["data"][0]["value"] = 121
        self.assertNotEqual(composition_fingerprint(changed)[0], fingerprint)
        self.assertFalse(composition_fingerprint(jam())[1])

    def test_alias_review_is_pinned_and_chains_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            review = root / "review.json"
            review.write_text(json.dumps({"complete": True, "suggested_group_aliases": {"copy": "original"}}))
            config = {"root": str(root), "seed": 42, "epochs": 5, "device": "cpu",
                      "chunks": [{"id": "fixture"}], "group_aliases_review": str(review),
                      "group_aliases_review_sha256": hashlib.sha256(review.read_bytes()).hexdigest()}
            path = root / "config.json"
            path.write_text(json.dumps(config))
            self.assertEqual(load_config(path)["group_aliases"], {"copy": "original"})
            review.write_text("{}")
            with self.assertRaisesRegex(ValueError, "review changed"):
                load_config(path)
            config.pop("group_aliases_review")
            config["group_aliases"] = {"copy": "original", "original": "third"}
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "no chains"):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
