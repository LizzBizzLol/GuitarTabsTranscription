"""Durable identity and accounting helpers for the separate GOAT stage."""
import hashlib
import json
import math
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from audio_utils import atomic_json_save
from process_monitor import require_space

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).with_name('config.json')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pin(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError('Registered identity changed: ' + str(path))
    else:
        atomic_json_save(value, path)


def safe_member(name, directory):
    p = PurePosixPath(name)
    if '\\' in name or p.is_absolute() or not p.parts or any(s in ('..', '.') or ':' in s for s in p.parts):
        raise ValueError('Unsafe ZIP member: ' + name)
    root = Path(directory).resolve()
    target = root.joinpath(*p.parts).resolve()
    if target == root or root not in target.parents:
        raise ValueError('ZIP member escaped source directory')
    return target


def resource_check(monitor, root, config):
    from guitarset_workflow import cpu_memory
    if monitor.stopping():
        raise InterruptedError('Stopped; committed GOAT receipts retained')
    ram = cpu_memory()
    if ram > config['ram_limit_gib'] * 2**30:
        raise MemoryError('GOAT worker RAM exceeds registered limit')
    require_space(root, reserve_gib=config['reserve_gib'])
    monitor.update(ram_bytes=ram)


class ActiveBudget:
    """Stopwatch for explicit GPU stages only, durable across process restarts."""
    def __init__(self, path, *, limit=72*3600, clock=time.monotonic):
        self.path = Path(path)
        self.limit = limit
        self.clock = clock
        self.lock = threading.RLock()
        self.data = read(path) if self.path.exists() else dict(used_seconds=0., limit_seconds=limit, active=False)
        if self.data['limit_seconds'] != limit:
            raise ValueError('GPU budget limit changed')
        if self.data.get('active'):
            raise ValueError('Unreconciled active GPU ledger; audit last stage before resume')
        if not math.isfinite(self.data['used_seconds']) or self.data['used_seconds'] < 0:
            raise ValueError('Invalid GPU accounting')
        atomic_json_save(self.data, self.path)

    def admission(self, remaining_seconds, evaluation_seconds=3600):
        if not math.isfinite(remaining_seconds) or remaining_seconds < 0:
            raise ValueError('Measured finite forecast required')
        return self.data['used_seconds'] + 1.3 * remaining_seconds + evaluation_seconds <= 66*3600

    @contextmanager
    def measure(self, stage):
        if self.data['used_seconds'] >= self.limit:
            raise InterruptedError('72 GPU-hour limit exhausted')
        if self.data['active']:
            raise ValueError('Nested GPU accounting is not permitted')
        self.data.update(active=True, stage=stage, pid=os.getpid())
        atomic_json_save(self.data, self.path)
        last = self.clock()
        quit = threading.Event()
        errors = []

        def tick():
            nonlocal last
            with self.lock:
                now = self.clock()
                self.data['used_seconds'] += min(max(0., now-last), 2.)
                last = now
                atomic_json_save(self.data, self.path)

        def beat():
            try:
                while not quit.wait(.5):
                    tick()
            except BaseException as exc:
                errors.append(exc)

        worker = threading.Thread(target=beat, daemon=True)
        worker.start()
        try:
            yield self
            if errors:
                raise errors[0]
        finally:
            quit.set()
            worker.join()
            tick()
            self.data.update(active=False)
            atomic_json_save(self.data, self.path)

    def expired(self):
        return self.data['used_seconds'] >= self.limit
