"""Resource scope, legacy-worker compatibility and crash cleanup."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from process_monitor import EventHistory, Monitor, read_json_snapshot
from audio_utils import atomic_json_save
from workflow_lock import workflow_lease


class LeaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_distinct_chunks_allowed_same_chunk_and_training_blocked(self):
        with workflow_lease(self.root, "prepare", "first"):
            with workflow_lease(self.root, "ingest", "second"):
                with self.assertRaisesRegex(ValueError, "Conflicting workflow"):
                    with workflow_lease(self.root, "verify", "first"):
                        self.fail("Same chunk must be exclusive")
                with self.assertRaisesRegex(ValueError, "Conflicting workflow"):
                    with workflow_lease(self.root, "queue"):
                        self.fail("Training must be exclusive")
        with workflow_lease(self.root, "pilot"):
            with self.assertRaisesRegex(ValueError, "Conflicting workflow"):
                with workflow_lease(self.root, "evaluate"):
                    self.fail("Two training/evaluation jobs must not overlap")
            with self.assertRaisesRegex(ValueError, "Conflicting workflow"):
                with workflow_lease(self.root, "extract", "third"):
                    self.fail("Do not prepare datasets under an active experiment")
        self.assertEqual(list((self.root / "workflow_locks").glob("*.lock")), [])

    def test_old_preparation_continues_and_unknown_legacy_worker_blocks(self):
        (self.root / "workflow.lock").write_text(str(os.getpid()))
        with Monitor(self.root / "monitors" / "prepare" / "first", "prepare", chunk="first"):
            with workflow_lease(self.root, "extract", "second"):
                self.assertTrue((self.root / "workflow.lock").exists())
            with self.assertRaisesRegex(ValueError, "Conflicting workflow"):
                with workflow_lease(self.root, "extract", "first"):
                    self.fail("Legacy data lease still holds")
        with self.assertRaisesRegex(ValueError, "Conflicting workflow"):
            with workflow_lease(self.root, "extract", "second"):
                self.fail("Unidentified legacy PID must block")

    def test_stale_lease_and_exception_release(self):
        locks = self.root / "workflow_locks"
        locks.mkdir()
        (locks / "exclusive.lock").write_text(json.dumps({"pid": 99999, "scope": "exclusive"}))
        with patch("workflow_lock.alive", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                with workflow_lease(self.root, "prepare", "first"):
                    raise RuntimeError("fixture")
        self.assertEqual(list(locks.glob("*.lock")), [])

    def test_hidden_event_does_not_remove_raw_history_or_new_runs(self):
        directory = self.root / "verify"
        with self.assertRaises(ValueError):
            with Monitor(directory, "verify"):
                raise ValueError("setup failure")
        reader = EventHistory()
        event = reader.read(self.root)[0]
        original = (directory / "events.jsonl").read_bytes()
        (self.root / "hidden_events.json").write_text(json.dumps({"ids": [event["id"]]}))
        self.assertEqual(reader.read(self.root), [])
        self.assertEqual(EventHistory().read(self.root), [])
        self.assertEqual((directory / "events.jsonl").read_bytes(), original)
        with Monitor(directory, "verify"):
            pass
        self.assertEqual(len(reader.read(self.root)), 1)
        self.assertEqual(reader.read(self.root)[0]["state"], "completed")

    def test_transient_windows_replace_denial_retries_same_atomic_file(self):
        target = self.root / "status.json"
        atomic_json_save({"old": True}, target)
        original = os.replace
        error = PermissionError("temporary sharing violation")
        error.winerror = 32
        calls = []
        def replace(source, destination):
            calls.append(source)
            if len(calls) == 1:
                raise error
            return original(source, destination)
        with patch("audio_utils.os.replace", side_effect=replace), patch("audio_utils.time.sleep"):
            atomic_json_save({"new": True}, target)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(read_json_snapshot(target), {"new": True})

    def test_persistent_windows_denial_preserves_old_file(self):
        target = self.root / "status.json"
        atomic_json_save({"old": True}, target)
        error = PermissionError("persistent denial")
        error.winerror = 5
        with patch("audio_utils.os.replace", side_effect=error) as replace, patch("audio_utils.time.sleep"):
            with self.assertRaises(PermissionError):
                atomic_json_save({"new": True}, target)
        self.assertEqual(replace.call_count, 10)
        self.assertEqual(read_json_snapshot(target), {"old": True})
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    @unittest.skipUnless(os.name == "nt", "Windows delete-sharing integration")
    def test_snapshot_closes_reader_before_decoding(self):
        target = self.root / "status.json"
        atomic_json_save({"old": True}, target)
        original = json.loads
        def load(payload):
            value = original(payload)
            atomic_json_save({"new": True}, target)
            return value
        with patch("process_monitor.json.loads", side_effect=load):
            self.assertEqual(read_json_snapshot(target), {"old": True})
        self.assertEqual(read_json_snapshot(target), {"new": True})
