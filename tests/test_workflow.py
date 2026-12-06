"""Small disposable acceptance fixtures; never run the real SynthTab queue."""
import io
import json
import os
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf
import torch

import test_infrastructure as fixtures
import models
from audio_utils import atomic_json_save
from dataset import GuitarDataset, split_for_group
from experiment_runner import MODEL_ORDER, PilotDataset, check_splits
from experiment_runner import pilot, queue, final_evaluate, main as run_workflow
from process_monitor import EventHistory, Monitor, ProgressEstimates, alive, dashboard_server, require_space, statuses
from synthtab_tools import archive_members, download, extract, prepare, verify
from review_synthtab import review
from train_utils import train_model


class Workflow(unittest.TestCase):
    def test_durable_history_across_runs_refresh_and_server_restart(self):
        directory = self.root / "history-worker"
        with Monitor(directory, "verify", chunk="fixture"):
            pass
        history = EventHistory()
        first = history.read(self.root)
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["state"], "completed")
        self.assertGreaterEqual(first[0]["duration_seconds"], 0)
        self.assertEqual(first, history.read(self.root))
        with self.assertRaises(ValueError):
            with Monitor(directory, "verify", chunk="fixture"):
                raise ValueError("fixture failure")
        second = history.read(self.root)
        self.assertEqual(len(second), 2)
        self.assertEqual(second[0]["state"], "error")
        self.assertEqual(second[0]["error"], "fixture failure")
        self.assertEqual(second, EventHistory().read(self.root))
        # A worker may be halfway through appending a line when the server polls.
        journal = directory / "events.jsonl"
        with journal.open("ab") as stream:
            stream.write(b'{"message":"completed","time":')
        self.assertEqual(second, history.read(self.root))
        with journal.open("ab") as stream:
            stream.write(b'9999999999}\n')
        self.assertEqual(len(history.read(self.root)), 3)

    def test_display_percent_smoothed_eta_phase_change_and_sleep(self):
        estimates = ProgressEstimates()
        def sample(stamp, done, total=1000, phase="crc", state="running"):
            with patch("process_monitor.time.time", return_value=stamp):
                return estimates.enrich([{"directory": "fixture", "pid": 123, "started_at": 0,
                    "heartbeat": stamp, "elapsed_seconds": stamp, "completed": done, "total": total,
                    "phase": phase, "unit": "bytes" if phase == "crc" else "tracks", "state": state}])[0]
        first = sample(10, 100)
        self.assertEqual(first["progress_percent"], 10)
        self.assertEqual(first["display_eta_seconds"], 90)
        sample(14, 140)
        third = sample(18, 240)
        self.assertEqual(third["display_speed"], 17.5)
        self.assertAlmostEqual(third["display_eta_seconds"], 760 / 17.5)
        self.assertIsNone(sample(22, 1, 10, "decode")["display_eta_seconds"])
        self.assertEqual(sample(26, 3, 10, "decode")["display_eta_seconds"], 14)
        self.assertIsNone(sample(100, 5, 10, "decode")["display_eta_seconds"])
        self.assertEqual(sample(104, 10, 10, "decode", "completed")["progress_percent"], 100)

    def setUp(self):
        self.fixture = fixtures.Acceptance()
        self.fixture.setUp()
        self.root = self.fixture.root

    def tearDown(self):
        self.fixture.tearDown()

    def archive(self, missing=False):
        audio = io.BytesIO()
        sf.write(audio, np.sin(np.arange(2048) / 20).astype("float32"), 16000, format="FLAC")
        path = self.root / "audio.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("electric/Song?/audio.flac", audio.getvalue())
        jams = self.root / "jams" / "Song_"
        jams.mkdir(parents=True)
        if not missing:
            (jams / "track.jams").write_text(json.dumps(fixtures.jam({6: [(0, 80, 0)]})), encoding="utf-8")
        return path, self.root / "unpacked", self.root / "jams"

    def test_full_integrity_mapping_and_resumable_prepare(self):
        archive, destination, jams = self.archive()
        with Monitor(self.root / "extract", "extract") as monitor:
            extract(archive, destination, monitor, reserve_gib=0)
        with Monitor(self.root / "verify", "verify") as monitor:
            report = verify(archive, destination, jams, monitor)
        self.assertEqual(report["files"], 1)
        self.assertEqual(report["flac"], 1)
        self.assertFalse(report["rejected"])
        with Monitor(self.root / "prep", "prepare") as monitor:
            result = prepare(self.root / "verify" / "verification.json", self.root / "prepared", monitor, reserve_gib=0)
        self.assertTrue(result["complete"])
        with patch("synthtab_tools.prepare_track", side_effect=AssertionError("Must reuse completed track")):
            with Monitor(self.root / "resume", "prepare") as monitor:
                same = prepare(self.root / "verify" / "verification.json", self.root / "prepared", monitor, reserve_gib=0)
        self.assertEqual(result, same)

    def test_rejection_review_reproduces_refusal_and_preserves_source(self):
        archive, destination, jams = self.archive()
        source = jams / "Song_" / "track.jams"
        source.write_text(json.dumps(fixtures.jam({6: [(0, 80, 25)]})), encoding="utf-8")
        original = source.read_bytes()
        with Monitor(self.root / "extract", "extract") as monitor:
            extract(archive, destination, monitor, reserve_gib=0)
        with Monitor(self.root / "verify", "verify") as monitor:
            verify(archive, destination, jams, monitor)
        with Monitor(self.root / "review", "review") as monitor:
            report = review(self.root / "verify" / "verification.json", jams,
                            self.root / "rejections.json", monitor)
        self.assertEqual(report["primary_counts"], {"fret_range": 1})
        self.assertEqual(report["eligible_tracks"], 0)
        self.assertEqual(report["rejected_tracks"], 1)
        self.assertEqual(report["rejections"][0]["evidence"]["unsupported_frets"][0]["fret"], 25)
        self.assertEqual(source.read_bytes(), original)
        source.write_text(json.dumps(fixtures.jam({6: [(0, 80, 24)]})), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "now passes"):
            with Monitor(self.root / "changed-review", "review") as monitor:
                review(self.root / "verify" / "verification.json", jams,
                       self.root / "rejections.json", monitor)

    def test_ingest_extracts_then_verifies_and_stops_on_failure(self):
        archive, destination, jams = self.archive()
        root = self.root / "workflow"
        chunk = {"id": "fixture", "archive": str(archive), "extraction_root": str(destination)}
        chunk["verification"] = str(root / "monitors" / "verify" / "fixture" / "verification.json")
        config = {"root": str(root), "jams_root": str(jams), "seed": 42,
                  "epochs": 5, "device": "cpu", "reserve_gib": 0, "chunks": [chunk]}
        path = self.root / "config.json"
        atomic_json_save(config, path)
        with patch("sys.argv", ["experiment_runner.py", "ingest", "--config", str(path), "--chunk", "fixture"]):
            run_workflow()
        self.assertTrue(json.loads(Path(chunk["verification"]).read_text())["complete"])
        status_path = root / "monitors" / "ingest" / "fixture" / "status.json"
        self.assertEqual(json.loads(status_path.read_text())["completed"], 2)
        (jams / "Song_" / "track.jams").unlink()
        with patch("sys.argv", ["experiment_runner.py", "ingest", "--config", str(path), "--chunk", "fixture"]):
            with self.assertRaisesRegex(ValueError, "JAMS"):
                run_workflow()
        self.assertEqual(json.loads(status_path.read_text())["state"], "error")
        self.assertEqual(list((root / "workflow_locks").glob("*.lock")), [])

    def test_corrupt_zip_flac_missing_jams_and_name_collisions(self):
        archive, destination, jams = self.archive(missing=True)
        with Monitor(self.root / "extract", "extract") as monitor:
            extract(archive, destination, monitor, reserve_gib=0)
        with self.assertRaisesRegex(ValueError, "JAMS"):
            with Monitor(self.root / "verify", "verify") as monitor:
                verify(archive, destination, jams, monitor)
        damaged = self.root / "damaged.zip"
        raw = bytearray(archive.read_bytes())
        with zipfile.ZipFile(archive) as z:
            info = z.infolist()[0]
            position = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
        raw[position + 20] ^= 1
        damaged.write_bytes(raw)
        with self.assertRaises(zipfile.BadZipFile):
            with Monitor(self.root / "bad", "extract") as monitor:
                extract(damaged, self.root / "badfiles", monitor, reserve_gib=0)
        badflac = self.root / "badflac.zip"
        with zipfile.ZipFile(badflac, "w") as z:
            z.writestr("electric/Song_/audio.flac", b"not audio")
        (jams / "Song_" / "track.jams").write_text(json.dumps(fixtures.jam()))
        with Monitor(self.root / "extract2", "extract") as monitor:
            extract(badflac, self.root / "baddecode", monitor, reserve_gib=0)
        with self.assertRaises(sf.LibsndfileError):
            with Monitor(self.root / "verify2", "verify") as monitor:
                verify(badflac, self.root / "baddecode", jams, monitor)
        for names in [("a?.flac", "a_.flac"), ("../outside",), ("A.flac", "a.flac")]:
            with zipfile.ZipFile(self.root / "collision.zip", "w") as z:
                for name in names:
                    z.writestr(name, b"x")
            with zipfile.ZipFile(self.root / "collision.zip") as z, self.assertRaises(ValueError):
                archive_members(z)
        with self.assertRaises(OSError):
            require_space(self.root, needed=10**18, reserve_gib=0)

    def test_monitor_completion_stop_crash_and_heartbeat(self):
        with Monitor(self.root / "ok", "test") as monitor:
            monitor.update(completed=1, total=2)
        self.assertEqual(statuses(self.root)[0]["state"], "completed")
        with Monitor(self.root / "stop", "test") as monitor:
            (monitor.directory / "stop.request").touch()
        self.assertEqual(json.loads((self.root / "stop" / "status.json").read_text())["state"], "stopped")
        with self.assertRaises(ValueError):
            with Monitor(self.root / "error", "test"):
                raise ValueError("expected")
        atomic_json_save({"state": "running", "pid": 99999999, "heartbeat": time.time()}, self.root / "ghost" / "status.json")
        ghost = [s for s in statuses(self.root) if "ghost" in s["directory"]][0]
        self.assertEqual(ghost["state"], "error")
        self.assertTrue(alive(os.getpid()))

    def test_pilot_bounds_and_cross_chunk_splits(self):
        train, val = self.fixture.data()
        pilot = PilotDataset(train, 16, 4)
        self.assertLessEqual(len(pilot), 4)
        self.assertEqual(pilot[0][0].shape, (1, 256))
        check_splits([{"train": train, "val": val}, {"train": train, "val": val}])
        with self.assertRaises(ValueError):
            check_splits([{"train": train}, {"val": train}])
        for name in ("songA", "songB", "Song_"):
            self.assertEqual(split_for_group(name), split_for_group(name))

    def test_periodic_resume_and_chunk_transition_all_four_models(self):
        train, val = self.fixture.data()
        val.split = "val"
        next_train = GuitarDataset([self.fixture.record("new-composition", "new")], self.root / "cache")
        def equal(a, b):
            if torch.is_tensor(a):
                self.assertTrue(torch.equal(a, b))
            elif isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for k in a:
                    equal(a[k], b[k])
            elif isinstance(a, (list, tuple)):
                self.assertEqual(len(a), len(b))
                for left, right in zip(a, b):
                    equal(left, right)
            else:
                self.assertEqual(a, b)
        for name in MODEL_ORDER:
            with self.subTest(model=name):
                cls = getattr(models, name)
                options = dict(num_epochs=1, batch_size=4, device="cpu", checkpoint_every_steps=2)
                torch.manual_seed(7)
                full = cls()
                opt = torch.optim.Adam(full.parameters(), lr=0.001)
                full_dir = self.root / (name + "full")
                history = train_model(full, opt, train, val, checkpoint_dir=full_dir, **options)
                torch.manual_seed(7)
                broken = cls()
                broken_opt = torch.optim.Adam(broken.parameters(), lr=0.001)
                resumed_dir = self.root / (name + "resume")
                def crash(epoch, batch, step, loss):
                    if step == 3:
                        raise KeyboardInterrupt()
                with self.assertRaises(KeyboardInterrupt):
                    train_model(broken, broken_opt, train, val, checkpoint_dir=resumed_dir, on_batch=crash, **options)
                checkpoint = torch.load(resumed_dir / "last_checkpoint.pt", weights_only=True)
                self.assertEqual(checkpoint["global_step"], 2)
                restored = cls()
                restored_opt = torch.optim.Adam(restored.parameters(), lr=0.001)
                actual = train_model(restored, restored_opt, train, val, checkpoint_dir=resumed_dir, **options)
                equal(history, actual)
                equal(full.state_dict(), restored.state_dict())
                equal(opt.state_dict(), restored_opt.state_dict())
                # Explicit transition retains Adam and RNG, resets epoch/history, uses new signature.
                stage_dir = self.root / (name + "stage2")
                train_model(restored, restored_opt, next_train, val, checkpoint_dir=stage_dir,
                            stage_from=resumed_dir / "last_checkpoint.pt", previous_epochs=1, anchor_dataset=val, **options)
                second = torch.load(stage_dir / "last_checkpoint.pt", weights_only=True)
                self.assertEqual(second["epoch"], 1)
                self.assertEqual(len(second["history"]), 1)
                self.assertGreater(second["global_step"], checkpoint["global_step"])
                self.assertIn("anchor_validation", second["history"][0])
                with self.assertRaisesRegex(ValueError, "configuration changed"):
                    train_model(restored, restored_opt, next_train, val, checkpoint_dir=resumed_dir, **options)

    def test_graceful_stop_and_incomplete_parent_rejection(self):
        train, val = self.fixture.data()
        model, optimizer = self.fixture.model()
        path = self.root / "stoptrain"
        train_model(model, optimizer, train, val, num_epochs=2, batch_size=4, device="cpu",
                    checkpoint_dir=path, checkpoint_every_steps=1000, should_stop=lambda: True)
        saved = torch.load(path / "last_checkpoint.pt", weights_only=True)
        self.assertEqual(saved["global_step"], 1)
        with self.assertRaisesRegex(ValueError, "completed previous stage"):
            train_model(model, optimizer, train, val, num_epochs=2, batch_size=4, device="cpu",
                        checkpoint_dir=self.root / "newstage", stage_from=path / "last_checkpoint.pt", previous_epochs=2)

    def test_full_synthetic_pilot_queue_and_final_test(self):
        config = {"root": str(self.root / "experiment"), "seed": 42, "epochs": 5,
                  "device": "cpu", "reserve_gib": 0, "chunks": []}
        groups = {split: next(f"group-{i}" for i in range(10000) if split_for_group(f"group-{i}") == split)
                  for split in ("train", "val", "test")}
        for chunk in ("first", "second"):
            records = []
            for split, group in groups.items():
                record = self.fixture.record(group, chunk + split, samples=512)
                records.append({"audio_path": record.audio_path, "labels_path": record.labels_path,
                                "group_id": group, "split": split})
            path = self.root / (chunk + "manifest.json")
            atomic_json_save({"version": 1, "seed": 42, "ratios": [0.8, 0.1, 0.1], "audio_config": {
                "sample_rate": 16000, "n_fft": 2048, "hop_length": 256, "n_mels": 256},
                "records": records, "cache_dir": str(self.root / "cache"), "complete": True, "skipped": []}, path)
            config["chunks"].append({"id": chunk, "manifest": str(path), "enabled": True})
        root = Path(config["root"])
        with Monitor(root / "monitors" / "pilot", "pilot") as monitor:
            pilot(config, monitor)
        self.assertTrue((root / "pilot_result.json").exists())
        with Monitor(root / "monitors" / "queue", "queue") as monitor:
            queue(config, monitor)
        result = json.loads((root / "queue_result.json").read_text())
        self.assertTrue(result["complete"])
        self.assertEqual(len(result["stages"]), 8)
        with Monitor(root / "monitors" / "resumequeue", "queue") as monitor:
            queue(config, monitor)
        with Monitor(root / "monitors" / "evaluation", "evaluation") as monitor:
            final_evaluate(config, monitor)
        self.assertEqual(len(json.loads((root / "final_test.json").read_text())), 8)

    def test_preparation_stop_after_track_then_resume(self):
        archive, destination, jams = self.archive()
        with zipfile.ZipFile(archive) as z:
            content = z.read(z.infolist()[0])
        with zipfile.ZipFile(archive, "a") as z:
            z.writestr("electric/Song?/second.flac", content)
        with Monitor(self.root / "extract", "extract") as monitor:
            extract(archive, destination, monitor, reserve_gib=0)
        with Monitor(self.root / "verify", "verify") as monitor:
            verify(archive, destination, jams, monitor)
        with Monitor(self.root / "prep", "prepare") as monitor:
            monitor.stopping = lambda: monitor.state["completed"] >= 1
            result = prepare(self.root / "verify" / "verification.json", self.root / "prepared", monitor, reserve_gib=0)
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["records"]), 1)
        from synthtab_tools import prepare_track
        with patch("synthtab_tools.prepare_track", wraps=prepare_track) as tracked:
            with Monitor(self.root / "resume", "prepare") as monitor:
                result = prepare(self.root / "verify" / "verification.json", self.root / "prepared", monitor, reserve_gib=0)
            self.assertEqual(tracked.call_count, 1)
        self.assertTrue(result["complete"])
        self.assertEqual(len(result["records"]), 2)

    def test_download_safe_range_and_unverified_source_refusal(self):
        source = {"verified": True, "url": "https://example.test/data.zip", "official_page": "https://example.test",
                  "size_bytes": 6, "required_extra_bytes": 0}
        target = self.root / "download.zip"
        partial = self.root / "download.zip.part"
        partial.write_bytes(b"ab")
        atomic_json_save({"source": source, "validator": '"one"'}, self.root / "download.zip.part.json")
        response = io.BytesIO(b"cdef")
        response.status = 206
        response.headers = {"ETag": '"one"', "Content-Range": "bytes 2-5/6"}
        response.geturl = lambda: source["url"]
        with patch("urllib.request.urlopen", return_value=response):
            with Monitor(self.root / "download", "download") as monitor:
                download(source, target, monitor, reserve_gib=0)
        self.assertEqual(target.read_bytes(), b"abcdef")
        with self.assertRaises(ValueError):
            with Monitor(self.root / "unverified", "download") as monitor:
                download({"verified": False}, self.root / "other.zip", monitor, reserve_gib=0)

    def test_time_checkpoint_threshold_and_validation_stop(self):
        train, val = self.fixture.data()
        val.split = "val"
        model, optimizer = self.fixture.model()
        counter = [0]
        def tick():
            counter[0] += 10
            return counter[0]
        saved = []
        with patch("train_utils.time.monotonic", side_effect=tick):
            train_model(model, optimizer, train, val, num_epochs=1, batch_size=4, device="cpu",
                        checkpoint_dir=self.root / "timed", checkpoint_every_steps=1000, checkpoint_every_seconds=5,
                        on_checkpoint=lambda path, step: saved.append(step))
        self.assertIn(1, saved)
        model, optimizer = self.fixture.model()
        stop = [False]
        directory = self.root / "valstop"
        def progress(done, total):
            stop[0] = True
        with self.assertRaises(InterruptedError):
            train_model(model, optimizer, train, val, num_epochs=1, batch_size=4, device="cpu", anchor_dataset=val,
                        checkpoint_dir=directory, should_stop=lambda: stop[0], on_validation=progress)
        state = torch.load(directory / "last_checkpoint.pt", weights_only=True)
        self.assertEqual(state["history"], [])
        model, optimizer = self.fixture.model()
        result = train_model(model, optimizer, train, val, num_epochs=1, batch_size=4, device="cpu",
                             anchor_dataset=val, checkpoint_dir=directory)
        self.assertEqual(len(result), 1)

    def test_dashboard_read_only_and_independent_lifecycle(self):
        with Monitor(self.root / "process", "test") as monitor:
            with dashboard_server(self.root, port=0) as server:
                self.assertEqual(server.server_address[0], "127.0.0.1")
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}"
                    with urlopen(url + "/") as response:
                        page = response.read().decode('utf-8')
                        self.assertIn('setInterval(refresh,1000)', page)
                        self.assertIn('if(refreshInFlight)return', page)
                    with urlopen(url + "/api/status") as response:
                        self.assertEqual(json.load(response)[0]["state"], "running")
                    with urlopen(url + "/api/history") as response:
                        self.assertEqual(json.load(response), [])
                    with self.assertRaises(HTTPError) as caught:
                        urlopen(Request(url + "/", data=b"stop"))
                    self.assertEqual(caught.exception.code, 405)
                    with self.assertRaises(HTTPError) as caught:
                        urlopen(url + "/../secret")
                    self.assertEqual(caught.exception.code, 404)
                finally:
                    server.shutdown()
                    thread.join()
            monitor.update(completed=2, total=2)
            monitor.flush()
            self.assertTrue(monitor.thread.is_alive())
            state = json.loads((monitor.directory / "status.json").read_text())
            self.assertEqual(state["state"], "running")
            self.assertEqual(state["completed"], 2)


if __name__ == "__main__":
    unittest.main()
