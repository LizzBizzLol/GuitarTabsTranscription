"""Streaming integrity checks, safe extraction and resumable preparation."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
import zipfile
import zlib
from dataclasses import asdict
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

from audio_utils import AudioConfig, atomic_json_save, external_path, file_identity
from dataset import VERSION, GuitarDataset, TrackRecord, jams_to_labels, prepare_track, split_for_group
from process_monitor import require_space


def archive_members(archive):
    """Explicit one-to-one Windows name mapping; no path traversal or collisions."""
    entries, seen = [], set()
    for info in archive.infolist():
        if info.is_dir():
            continue
        raw = PurePosixPath(info.filename)
        if not raw.parts or raw.is_absolute() or ".." in raw.parts or "\\" in info.filename or ":" in info.filename or (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError(f"Unsafe ZIP path: {info.filename}")
        mapped = "/".join(part.replace("?", "_") for part in raw.parts)
        if any(any(c in part for c in '<>"|*') or part.endswith((" ", ".")) for part in PurePosixPath(mapped).parts):
            raise ValueError(f"Unsupported Windows name: {info.filename}")
        reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
        if any(part.split(".")[0].upper() in reserved for part in PurePosixPath(mapped).parts):
            raise ValueError(f"Reserved Windows name: {info.filename}")
        key = mapped.casefold()
        if key in seen:
            raise ValueError(f"Ambiguous Windows names: {mapped}")
        seen.add(key)
        entries.append((info, mapped))
    return entries


def annotation(audio, audio_root, jams_root):
    for parent in audio.parents:
        if parent == Path(audio_root).resolve().parent:
            break
        candidate = Path(jams_root) / parent.name
        if candidate.is_dir():
            files = list(candidate.glob("*.jams"))
            if len(files) != 1:
                raise ValueError(f"Expected one JAMS for {audio}; found {len(files)}")
            return files[0], re.split(r"__\d+", parent.name, maxsplit=1)[0]
    raise ValueError(f"Missing JAMS for {audio}")


def crc_stream(stream, monitor=None, **fields):
    crc = count = 0
    while block := stream.read(2**20):
        crc = zlib.crc32(block, crc)
        count += len(block)
        if monitor:
            if monitor.stopping():
                raise InterruptedError("Stop requested")
            monitor.update(completed=monitor.state["completed"] + len(block), **fields)
    return crc & 0xffffffff, count


def extract(archive_path, destination, monitor, reserve_gib=100):
    destination = external_path(destination)
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive_members(archive)
        needed = sum(info.file_size for info, name in entries if not (destination / name).exists())
        require_space(destination, needed, reserve_gib)
        monitor.update(total=sum(info.file_size for info, _ in entries), unit="bytes")
        for info, name in entries:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                with target.open("rb") as stream:
                    crc, size = crc_stream(stream, monitor, current_file=name)
                if (crc, size) != (info.CRC, info.file_size):
                    raise ValueError(f"Existing file CRC mismatch: {target}")
                continue
            temporary = target.with_name(target.name + ".extract.tmp")
            with archive.open(info) as source, temporary.open("wb") as output:
                while block := source.read(2**20):
                    if monitor.stopping():
                        raise InterruptedError("Stop requested")
                    require_space(destination, len(block), reserve_gib)
                    output.write(block)
                    monitor.update(completed=monitor.state["completed"] + len(block), current_file=name)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, target)
            monitor.update(last_success=name)
        atomic_json_save({"archive": file_identity(archive_path), "mapping": [
            {"zip_name": i.filename, "disk_name": n, "size": i.file_size, "crc": i.CRC} for i, n in entries]},
            monitor.directory / "name_mapping.json")


def verify(archive_path, destination, jams_root, monitor):
    """Check every ZIP byte, every extracted CRC and every decoded FLAC sample."""
    destination = Path(destination).resolve()
    rejected, tracks = [], []
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive_members(archive)
        monitor.update(total=2 * sum(i.file_size for i, _ in entries), phase="crc", unit="bytes")
        atomic_json_save({"mapping": [{"zip_name": i.filename, "disk_name": n} for i, n in entries]}, monitor.directory / "name_mapping.json")
        for info, name in entries:
            with archive.open(info) as source:
                crc, size = crc_stream(source, monitor, current_file=info.filename)
            if (crc, size) != (info.CRC, info.file_size):
                raise ValueError(f"ZIP CRC mismatch: {info.filename}")
            path = destination / name
            with path.open("rb") as source:
                crc, size = crc_stream(source, monitor, current_file=str(path))
            if (crc, size) != (info.CRC, info.file_size):
                raise ValueError(f"Extracted CRC mismatch: {path}")
            monitor.update(last_success=str(path))
        audio = [destination / n for i, n in entries if n.lower().endswith(".flac")]
        monitor.update(total=len(audio), completed=0, phase="decode", unit="tracks")
        for index, path in enumerate(audio):
            monitor.update(current_file=str(path))
            jams, group = annotation(path, destination, jams_root)
            decoded = 0
            with sf.SoundFile(path) as stream:
                frames, rate = stream.frames, stream.samplerate
                for block in stream.blocks(blocksize=65536, dtype="float32", always_2d=True):
                    if monitor.stopping():
                        raise InterruptedError("Stop requested")
                    if not np.isfinite(block).all():
                        raise ValueError(f"Non-finite audio: {path}")
                    decoded += len(block)
                if decoded != frames or decoded <= 0:
                    raise ValueError(f"Incomplete FLAC decode: {path}")
            num_frames = math.ceil(frames * 16000 / rate) // 256 + 1
            try:
                jams_to_labels(jams, num_frames)
                tracks.append({"audio": file_identity(path), "jams": file_identity(jams), "group_id": group,
                               "frames": num_frames, "duration": frames / rate})
            except ValueError as exc:
                rejected.append({"audio_path": str(path), "reason": str(exc)})
                monitor.event("annotation_rejected", audio=str(path), reason=str(exc))
            monitor.update(completed=index + 1, current_file=str(path), last_success=str(path))
            monitor.event("decoded", file=str(path), frames=frames)
    report = {"archive": file_identity(archive_path), "destination": str(destination), "complete": True,
              "files": len(entries), "flac": len(audio), "tracks": tracks, "rejected": rejected,
              "estimated_cache_bytes": sum(t["frames"] * (256 * 4 + 6 * 8) for t in tracks)}
    atomic_json_save(report, monitor.directory / "verification.json")
    return report


def prepare(report_path, output, monitor, aliases=None, reserve_gib=100):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if not report.get("complete"):
        raise ValueError("Full integrity verification required")
    if file_identity(report["archive"]["path"]) != report["archive"]:
        raise ValueError("Archive changed since verification")
    output = external_path(output)
    aliases = aliases or {}
    signature = hashlib.sha256(json.dumps([report, aliases], sort_keys=True).encode()).hexdigest()
    path = output / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "version": VERSION, "seed": 42, "ratios": [0.8, 0.1, 0.1], "audio_config": asdict(AudioConfig()),
        "cache_dir": str(output / "features"), "records": [], "skipped": report["rejected"],
        "preparation_signature": signature, "complete": False}
    if manifest.get("preparation_signature") != signature:
        raise ValueError("Preparation source/config changed; use a new output directory")
    done = {item["audio_path"] for item in manifest["records"]}
    remaining = [t for t in report["tracks"] if t["audio"]["path"] not in done]
    require_space(output, sum(t["frames"] * (256 * 4 + 6 * 8) for t in remaining), reserve_gib)
    monitor.update(total=len(report["tracks"]), completed=len(done), unit="tracks")
    for track in report["tracks"]:
        if monitor.stopping():
            return manifest
        for key in ("audio", "jams"):
            if file_identity(track[key]["path"]) != track[key]:
                raise ValueError(f"Source changed after verification: {track[key]['path']}")
        audio = track["audio"]["path"]
        monitor.update(current_file=audio)
        if audio in done:
            item = next(i for i in manifest["records"] if i["audio_path"] == audio)
            GuitarDataset([TrackRecord(**{k: item[k] for k in ("audio_path", "labels_path", "group_id")})], manifest["cache_dir"])
            continue
        require_space(output, track["frames"] * (256 * 4 + 6 * 8), reserve_gib)
        group = aliases.get(track["group_id"], track["group_id"])
        name = hashlib.sha256(audio.encode()).hexdigest() + ".pt"
        record = prepare_track(audio, track["jams"]["path"], group, output / "labels" / name, output / "features")
        manifest["records"].append(dict(asdict(record), split=split_for_group(group)))
        atomic_json_save(manifest, path)
        monitor.update(completed=len(manifest["records"]), current_file=audio, last_success=audio)
        monitor.event("prepared", audio=audio, group_id=group)
    manifest["complete"] = True
    atomic_json_save(manifest, path)
    return manifest


def download(source, target, monitor, reserve_gib=100):
    """Resume only with unchanged ETag/Last-Modified and correct Content-Range."""
    if (not source.get("verified") or not source.get("official_page") or not source.get("size_bytes") or
            type(source.get("required_extra_bytes")) is not int or source["required_extra_bytes"] < 0):
        raise ValueError("Confirm official URL, size, availability and extraction/cache/temp budget before download")
    url = source["url"]
    remote_identity = None
    if source.get("provider") == "public_box":
        from box_source import resolve_public_box
        metadata, resolved_url, _ = resolve_public_box(source["official_page"])
        remote_identity = {"size": metadata["size"], "sha1": metadata["sha1"],
                           "version": metadata["file_version"]["id"]}
        if (resolved_url != url or remote_identity != source.get("remote_identity")
                or metadata["name"] != source["expected_name"] or metadata["size"] != source["size_bytes"]
                or metadata["sha1"] != source.get("sha1")):
            raise ValueError("Official Box file changed; review its identity and budget again")
    if not url.startswith("https://"):
        raise ValueError("HTTPS download required")
    target = external_path(target)
    if target.exists():
        raise ValueError("Target exists; verify it instead of replacing")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    metadata = partial.with_name(partial.name + ".json")
    start = partial.stat().st_size if partial.exists() else 0
    size = source["size_bytes"]
    require_space(target.parent, size - start + source["required_extra_bytes"], reserve_gib)
    saved = json.loads(metadata.read_text()) if metadata.exists() else {}
    if start > size:
        raise ValueError("Partial download exceeds the confirmed size")
    if start and (saved.get("source") != source or not (saved.get("validator") or
            remote_identity and saved.get("remote_identity") == remote_identity)):
        raise ValueError("Partial download has no trusted source validator")
    def finish():
        if source.get("sha1"):
            digest = hashlib.sha1()
            monitor.update(total=size, completed=0, unit="bytes", phase="sha1")
            with partial.open("rb") as stream:
                while block := stream.read(2**20):
                    if monitor.stopping():
                        return
                    digest.update(block)
                    monitor.update(completed=monitor.state["completed"] + len(block))
            if digest.hexdigest() != source["sha1"]:
                raise ValueError("Downloaded file SHA-1 differs from the official file")
        os.replace(partial, target)
        monitor.update(last_success=str(target))
    if start == size:
        finish()
        return
    headers = {"Range": f"bytes={start}-", "Accept-Encoding": "identity"}
    if start and saved.get("validator"):
        headers["If-Range"] = saved["validator"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("Download redirected away from HTTPS")
        if start and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-")):
            raise ValueError("Server cannot safely resume this partial download")
        if response.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match or int(match[1]) != start or int(match[3]) != size or int(match[2]) != size - 1:
                raise ValueError("Server range differs from confirmed file size")
        validator = response.headers.get("ETag") or response.headers.get("Last-Modified")
        if start and saved.get("validator") and validator != saved["validator"]:
            raise ValueError("Download source changed")
        atomic_json_save({"source": source, "validator": validator, "remote_identity": remote_identity}, metadata)
        monitor.update(total=size, completed=start, unit="bytes", phase="download", current_file=target.name)
        with partial.open("ab") as stream:
            while block := response.read(2**20):
                if monitor.stopping():
                    return
                require_space(target.parent, len(block), reserve_gib)
                stream.write(block)
                monitor.update(completed=monitor.state["completed"] + len(block))
            stream.flush()
            os.fsync(stream.fileno())
    if partial.stat().st_size != size:
        raise ValueError("Downloaded size differs from official size")
    finish()
