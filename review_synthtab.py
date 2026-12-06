"""Read-only source audit; never repair or discard individual annotated notes."""
from __future__ import annotations

import argparse
import contextlib
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import traceback

import soundfile as sf

from audio_utils import atomic_json_save, external_path, file_identity
from dataset import jams_to_labels
from process_monitor import Monitor
from synthtab_tools import annotation


def annotation_evidence(jam):
    """Report raw tick intervals, including all issues beyond the first refusal."""
    strings = [a for a in jam["annotations"] if a["namespace"] == "note_tab"]
    tempos = [a for a in jam["annotations"] if a["namespace"] == "tempo"]
    coverage = max((e["time"] + e["duration"] for a in tempos for e in a["data"]), default=0)
    result = {"strings": [], "unsupported_frets": [], "outside_tempo": [], "conflicts": [],
              "tempo_end_tick": coverage, "declared_duration_ticks": jam.get("file_metadata", {}).get("duration")}
    for a in strings:
        index = a["sandbox"]["string_index"]
        result["strings"].append({"index": index, "tuning": a["sandbox"]["open_tuning"],
                                  "notes": len(a["data"])})
        notes = sorted((n["time"], n["time"] + n["duration"], n["value"]["fret"]) for n in a["data"])
        active = []
        for start, end, fret in notes:
            note = {"string": index, "start_tick": start, "end_tick": end, "fret": fret}
            if not 0 <= fret <= 24:
                result["unsupported_frets"].append(note)
            if start < 0 or end > coverage + 1e-7:
                result["outside_tempo"].append(note)
            active = [old for old in active if old[1] > start + 1e-10]
            for old in active:
                if old[2] != fret:
                    result["conflicts"].append({"string": index, "first": list(old), "second": [start, end, fret]})
            active.append((start, end, fret))
    return result


def composition_fingerprint(jam):
    """Exact musical equality only: no fuzzy title matching or metadata guesses."""
    parts = []
    active = False
    for a in jam["annotations"]:
        if a["namespace"] == "tempo":
            parts.append(["tempo", sorted((n["time"], n["duration"], n["value"]) for n in a["data"])])
        elif a["namespace"] == "note_tab":
            notes = sorted((n["time"], n["duration"], n["value"]["fret"]) for n in a["data"])
            active |= bool(notes)
            parts.append(["string", a["sandbox"]["string_index"], a["sandbox"]["open_tuning"], notes])
    payload = sorted(parts, key=lambda p: json.dumps(p, sort_keys=True))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), active


def review(report_path, jams_root, output, monitor):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if not report.get("complete") or file_identity(report["archive"]["path"]) != report["archive"]:
        raise ValueError("Unchanged, completed verification is required")
    rejected_by_audio = {r["audio_path"]: r for r in report["rejected"]}
    tracks = report["tracks"] + [{"audio": {"path": p}} for p in rejected_by_audio]
    monitor.update(total=len(tracks), unit="tracks")
    groups, active_groups, details = defaultdict(list), set(), []
    for i, track in enumerate(tracks):
        if monitor.stopping():
            raise InterruptedError("Stop requested")
        audio = track["audio"]["path"]
        monitor.update(current_file=audio)
        jams, group = annotation(Path(audio), report["destination"], jams_root)
        if "jams" in track and file_identity(jams) != track["jams"]:
            raise ValueError(f"Annotation changed since verification: {jams}")
        jam = json.loads(jams.read_text(encoding="utf-8-sig"))
        fingerprint, active = composition_fingerprint(jam)
        groups[group].append(fingerprint)
        if active:
            active_groups.add(group)
        if audio in rejected_by_audio:
            info = sf.info(audio)
            frames = math.ceil(info.frames * 16000 / info.samplerate) // 256 + 1
            try:
                jams_to_labels(jams, frames)
            except ValueError as exc:
                if str(exc) != rejected_by_audio[audio]["reason"]:
                    raise ValueError(f"Refusal changed since verification: {audio}") from exc
            else:
                raise ValueError(f"Previously rejected annotation now passes: {audio}")
            evidence = annotation_evidence(jam)
            reason = rejected_by_audio[audio]["reason"]
            if "string_index" in reason:
                category = "string_count"
            elif "Unsupported fret/duration" in reason:
                category = "fret_range"
            elif "outside tempo coverage" in reason:
                category = "tempo_coverage"
            elif "Conflicting simultaneous" in reason:
                category = "conflicting_frets"
            else:
                category = "other"
            details.append({"audio_path": audio, "jams": file_identity(jams), "group_id": group,
                            "primary_category": category, "reason": reason,
                            "audio_seconds": info.duration, "evidence": evidence})
        monitor.update(completed=i + 1, last_success=audio)
    equivalent = defaultdict(list)
    for group, fingerprints in groups.items():
        if group in active_groups:
            signature = hashlib.sha256(json.dumps(sorted(fingerprints)).encode()).hexdigest()
            equivalent[signature].append(group)
    duplicates = [sorted(g) for g in equivalent.values() if len(g) > 1]
    result = {"verification": file_identity(report_path), "complete": True,
              "policy": "Exclude whole rejected tracks; no clipping, tempo extrapolation or string removal",
              "eligible_tracks": len(report["tracks"]), "rejected_tracks": len(details),
              "primary_counts": dict(Counter(d["primary_category"] for d in details)),
              "rejections": details, "exact_duplicate_composition_groups": duplicates,
              "suggested_group_aliases": {name: cluster[0] for cluster in duplicates for name in cluster[1:]},
              "duplicate_scope": "Identical multiset of all instrumental parts in this chunk, including tempo/tuning/notes; excludes entirely silent groups"}
    atomic_json_save(result, external_path(output))
    monitor.event("reviewed", counts=result["primary_counts"], duplicate_groups=len(duplicates))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="training_config.json")
    parser.add_argument("--chunk", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    chunk = next(c for c in config["chunks"] if c["id"] == args.chunk)
    root = Path(config["root"])
    directory = external_path(root / "monitors" / "review" / args.chunk)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "stdout.log").open("a", encoding="utf-8") as out, (directory / "stderr.log").open("a", encoding="utf-8") as err:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                with Monitor(directory, "review", chunk=args.chunk) as monitor:
                    result = review(chunk["verification"], config["jams_root"],
                                    root / "reviews" / args.chunk / "rejections.json", monitor)
                    print(json.dumps({"counts": result["primary_counts"],
                                      "duplicate_clusters": len(result["exact_duplicate_composition_groups"]),
                                      "aliases": result["suggested_group_aliases"]}, ensure_ascii=False))
            except BaseException:
                traceback.print_exc()
                raise
