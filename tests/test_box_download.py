"""Public Box identity, safe range resume and durable terminal snapshots."""
import hashlib
import io
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import zipfile

import test_infrastructure
from audio_utils import atomic_json_save
from box_source import RemoteZipReader, resolve_public_box
from process_monitor import EventHistory, Monitor, PAGE
from synthtab_tools import download


class BoxDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.identity = {"size": 6, "sha1": hashlib.sha1(b"abcdef").hexdigest(), "version": "v1"}
        self.source = {"verified": True, "provider": "public_box", "url": "https://example.test/data.zip",
            "official_page": "https://rochester.app.box.com/v/SynthTab-Full/file/123",
            "expected_name": "data.zip", "size_bytes": 6, "required_extra_bytes": 0,
            "sha1": self.identity["sha1"], "remote_identity": self.identity}
        self.metadata = {"size": 6, "sha1": self.identity["sha1"], "name": "data.zip", "file_version": {"id": "v1"}}
        self.target = self.root / "data.zip"
        self.partial = self.root / "data.zip.part"

    def tearDown(self):
        self.temp.cleanup()

    def saved(self, data):
        self.partial.write_bytes(data)
        atomic_json_save({"source": self.source, "validator": None, "remote_identity": self.identity},
                         self.root / "data.zip.part.json")

    def response(self, data=b"cdef"):
        response = io.BytesIO(data)
        response.status = 206
        response.headers = {"Content-Range": "bytes 2-5/6"}
        response.geturl = lambda: self.source["url"]
        return response

    def test_box_resume_without_etag_checks_version_and_full_sha1(self):
        self.saved(b"ab")
        with patch("box_source.resolve_public_box", return_value=(self.metadata, self.source["url"], {})), \
             patch("urllib.request.urlopen", return_value=self.response()) as request:
            with Monitor(self.root / "monitor", "download") as monitor:
                download(self.source, self.target, monitor, reserve_gib=0)
        self.assertEqual(self.target.read_bytes(), b"abcdef")
        self.assertIsNone(request.call_args[0][0].get_header("If-range"))

    def test_changed_remote_version_blocks_resume(self):
        self.saved(b"ab")
        changed = dict(self.metadata, file_version={"id": "v2"})
        with patch("box_source.resolve_public_box", return_value=(changed, self.source["url"], {})):
            with self.assertRaisesRegex(ValueError, "Box file changed"):
                with Monitor(self.root / "monitor", "download") as monitor:
                    download(self.source, self.target, monitor, reserve_gib=0)
        self.assertEqual(self.partial.read_bytes(), b"ab")

    def test_sha1_failure_never_publishes_final_archive(self):
        self.saved(b"ab")
        with patch("box_source.resolve_public_box", return_value=(self.metadata, self.source["url"], {})), \
             patch("urllib.request.urlopen", return_value=self.response(b"cdeX")):
            with self.assertRaisesRegex(ValueError, "SHA-1"):
                with Monitor(self.root / "monitor", "download") as monitor:
                    download(self.source, self.target, monitor, reserve_gib=0)
        self.assertFalse(self.target.exists())
        self.assertTrue(self.partial.exists())

    def test_complete_partial_resumes_hash_without_invalid_eof_range(self):
        self.saved(b"abcdef")
        with patch("box_source.resolve_public_box", return_value=(self.metadata, self.source["url"], {})), \
             patch("urllib.request.urlopen", side_effect=AssertionError("No download required")):
            with Monitor(self.root / "monitor", "download") as monitor:
                download(self.source, self.target, monitor, reserve_gib=0)
        self.assertEqual(self.target.read_bytes(), b"abcdef")

    def test_box_vanity_resolves_canonical_public_name_without_tokens(self):
        file_page = "Box.prefetchedData = " + json.dumps({"preview_metadata": {
            "id": "123", "is_download_available": True, "size": 6}}) + ";"
        root_page = "Box.postStreamData = " + json.dumps({"/app-api/enduserapp/shared-item": {"sharedName": "canonical123"}}) + ";"
        opener = Mock()
        opener.open.side_effect = [io.BytesIO(file_page.encode()), io.BytesIO(root_page.encode())]
        with patch("urllib.request.build_opener", return_value=opener):
            metadata, url, headers = resolve_public_box(self.source["official_page"])
        self.assertIn("shared_name=canonical123", url)
        self.assertIn("file_id=f_123", url)
        self.assertEqual(headers, {})
        self.assertEqual(metadata["size"], 6)
        with self.assertRaisesRegex(ValueError, "official Rochester"):
            resolve_public_box("https://attacker.test/v/SynthTab-Full/file/123")

    def test_remote_zip_directory_uses_verified_ranges(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("track.flac", b"abcdef")
        data = buffer.getvalue()
        def response(request, **kwargs):
            start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
            result = io.BytesIO(data[start:end + 1])
            result.status = 206
            result.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
            return result
        with patch("urllib.request.urlopen", side_effect=response):
            with zipfile.ZipFile(RemoteZipReader("https://example.test", len(data))) as archive:
                self.assertEqual(archive.infolist()[0].file_size, 6)

    def test_history_keeps_final_snapshots_and_crashed_workers(self):
        directory = self.root / "worker"
        with Monitor(directory, "prepare") as monitor:
            monitor.update(completed=2, total=2)
        records = EventHistory().read(self.root)
        self.assertEqual(records[0]["details"]["completed"], 2)
        atomic_json_save({"state": "running", "kind": "prepare", "pid": 99999999,
                          "started_at": 1, "heartbeat": 10, "elapsed_seconds": 9}, self.root / "crash" / "status.json")
        errors = [e for e in EventHistory().read(self.root) if e["state"] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("Process disappeared", errors[0]["error"])
        self.assertIn('role="tablist"', PAGE)
        self.assertIn('setInterval(refresh,1000)', PAGE)
        self.assertIn('if(refreshInFlight)return', PAGE)
        self.assertIn('finally{refreshInFlight=false}', PAGE)
        self.assertIn("all.filter(s=>['running','waiting'].includes(s.state))", PAGE)
