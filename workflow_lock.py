"""Atomic resource leases: different data chunks may run, training is exclusive."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import time

from audio_utils import atomic_json_save
from process_monitor import alive, statuses

DATA_COMMANDS = {"download", "extract", "verify", "prepare", "ingest"}


@contextlib.contextmanager
def registry_guard(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "registry.guard").open("a+b") as stream:
        if stream.seek(0, 2) == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            deadline = time.monotonic() + 10
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Workflow registry is busy")
                    time.sleep(0.05)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


@contextlib.contextmanager
def workflow_lease(root, command, chunk=None):
    root = Path(root)
    scope = "isolated_cpu" if command == "guitarset_prepare" and chunk == "guitarset" else "data" if command in DATA_COMMANDS else "exclusive"
    if scope in ("data", "isolated_cpu") and (not chunk or Path(chunk).name != chunk or chunk in (".", "..")):
        raise ValueError("Data workflows require a path-safe chunk ID")
    locks = root / "workflow_locks"
    lease = {"pid": os.getpid(), "scope": scope, "chunk": chunk, "command": command}
    path = locks / (f"chunk-{chunk}.lock" if scope in ("data", "isolated_cpu") else "exclusive.lock")
    with registry_guard(locks):
        occupied = []
        legacy = root / "workflow.lock"
        if legacy.exists():
            pid = int(legacy.read_text())
            if alive(pid):
                # Let already-running pre-upgrade workers finish without a restart.
                matches = [s for s in statuses(root / "monitors") if s.get("pid") == pid and s["state"] == "running"]
                old = matches[0] if len(matches) == 1 else {}
                occupied.append({"pid": pid, "scope": "data" if old.get("kind") in DATA_COMMANDS else "exclusive",
                                 "chunk": old.get("chunk")})
            else:
                legacy.unlink()
        for existing in locks.glob("*.lock"):
            saved = json.loads(existing.read_text())
            if alive(saved["pid"]):
                occupied.append(saved)
            else:
                existing.unlink()
        for saved in occupied:
            # Only the new Dev workflows may overlap independent GuitarSet I/O/CPU.
            dev_jobs = {"dev_lr_trial", "dev_error_examples"}
            saved_guitarset = saved.get("chunk") == "guitarset" and saved.get("scope") in ("data", "isolated_cpu")
            if command in dev_jobs and saved_guitarset:
                continue
            if scope == "isolated_cpu" and saved.get("command") in dev_jobs:
                continue
            if scope == "exclusive" or saved["scope"] == "exclusive" or saved.get("chunk") == chunk:
                raise ValueError(f"Conflicting workflow: PID {saved['pid']}, chunk={saved.get('chunk')}")
        atomic_json_save(lease, path)
    try:
        yield
    finally:
        with registry_guard(locks):
            if path.exists() and json.loads(path.read_text()) == lease:
                path.unlink()


@contextlib.contextmanager
def waiting_workflow_lease(root, command, monitor, chunk=None):
    """Publish waiting before acquisition; cancellation never bypasses a lease."""
    while True:
        if monitor.stopping():
            raise InterruptedError("Stopped while waiting for resource lease")
        lease = workflow_lease(root, command, chunk)
        try:
            lease.__enter__()
        except ValueError as error:
            if not str(error).startswith("Conflicting workflow:"):
                raise
            monitor.update(state="waiting", phase=str(error), total=0)
            time.sleep(1)
        else:
            break
    try:
        monitor.update(state="running", phase="Resource lease acquired")
        yield
    finally:
        lease.__exit__(None, None, None)
