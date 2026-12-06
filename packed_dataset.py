"""Resumable lossless shards for diagnostics and training; originals stay untouched."""
from __future__ import annotations

import bisect
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from audio_utils import atomic_json_save, file_identity
from dataset import feature_cache_path
from process_monitor import require_space, read_json_snapshot


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def source_identities(data):
    return [dict(audio=file_identity(r.audio_path), labels=file_identity(r.labels_path),
                 annotation=file_identity(data._annotations[i]['path']),
                 features=file_identity(feature_cache_path(r.audio_path, data.cache_dir, data.config)))
            for i, r in enumerate(data.records)]


class BatchedDataset(Dataset):
    def __init__(self, source):
        self.source = source
        self.checkpoint_signature = source.checkpoint_signature

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        return self.source[index]

    def __getitems__(self, indices):
        return self.source.get_batch(indices)

    def assert_unchanged(self):
        self.source.assert_unchanged()


def verify_shard(folder, item):
    for key in ('features', 'labels'):
        path = folder / item[key]['name']
        if file_identity(path) != item[key]['identity'] or sha256(path) != item[key]['sha256']:
            raise ValueError(f'Packed shard changed/corrupt: {path}')
    features = np.load(folder / item['features']['name'], mmap_mode='r', allow_pickle=False)
    labels = np.load(folder / item['labels']['name'], mmap_mode='r', allow_pickle=False)
    try:
        count = item['stop'] - item['start']
        if features.shape != (count, 256) or features.dtype != np.float32 or labels.shape != (count, 6) or labels.dtype != np.int64:
            raise ValueError('Packed shard shape/dtype mismatch')
        for start in range(0, count, 65536):
            f, y = features[start:start + 65536], labels[start:start + 65536]
            if not np.isfinite(f).all() or y.min() < 0 or y.max() > 25:
                raise ValueError('Invalid packed values')
    finally:
        features._mmap.close()
        labels._mmap.close()


def prepare_packed(source, folder, monitor, *, reserve_gib=100, shard_bytes=2**30):
    if source.context_frames != 1 or source.config.n_mels != 256:
        raise ValueError('Packed benchmark requires context=1 and 256 Mel bins')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = source_identities(source)
    signature = source.checkpoint_signature
    rows = shard_bytes // (256 * 4 + 6 * 8)
    if rows < 1:
        raise ValueError('Shard limit cannot hold one frame')
    manifest_path = folder / 'manifest.json'
    if manifest_path.exists():
        manifest = read_json_snapshot(manifest_path)
        if manifest['sources'] != identity or manifest['signature'] != signature or manifest['shard_bytes'] != shard_bytes:
            raise ValueError('Packed source/config changed; use a new packing directory')
        for item in manifest['shards']:
            verify_shard(folder, item)
        monitor.update(total=len(source), completed=len(source), unit='frames', phase='packing_verified')
        return manifest_path
    total_shards = (len(source) + rows - 1) // rows
    remaining = sum(min(rows, len(source) - n * rows) * 1072 + 512 for n in range(total_shards)
                    if not (folder / f'{n:05d}.json').exists())
    remaining += (len(json.dumps(identity).encode()) + 4096) * (total_shards + 1)
    require_space(folder, remaining, reserve_gib)
    shards = []
    for ordinal, start in enumerate(range(0, len(source), rows)):
        if monitor.stopping():
            raise InterruptedError('Packing stopped')
        stop = min(start + rows, len(source))
        receipt = folder / f'{ordinal:05d}.json'
        if receipt.exists():
            item = read_json_snapshot(receipt)
            if item['sources'] != identity or item['signature'] != signature or (item['start'], item['stop']) != (start, stop):
                raise ValueError('Packing receipt/source mismatch')
            verify_shard(folder, item)
        else:
            require_space(folder, (stop - start) * 1072 + 512, reserve_gib)
            paths = {key: folder / f'{ordinal:05d}_{key}.npy' for key in ('features', 'labels')}
            temporary = {key: path.with_suffix('.partial.npy') for key, path in paths.items()}
            arrays = dict(features=np.lib.format.open_memmap(temporary['features'], mode='w+', dtype=np.float32, shape=(stop - start, 256)),
                          labels=np.lib.format.open_memmap(temporary['labels'], mode='w+', dtype=np.int64, shape=(stop - start, 6)))
            try:
                cursor = start
                while cursor < stop:
                    if monitor.stopping():
                        raise InterruptedError('Packing stopped inside shard')
                    track = bisect.bisect_right(source._offsets, cursor) - 1
                    features, labels = source._load_track(track)
                    end = min(stop, source._offsets[track + 1])
                    local = cursor - source._offsets[track]
                    for block in range(cursor, end, 65536):
                        if monitor.stopping():
                            raise InterruptedError('Packing stopped inside shard')
                        count = min(65536, end - block)
                        offset = local + block - cursor
                        f = features[offset:offset + count].numpy()
                        y = labels[offset:offset + count].numpy()
                        arrays['features'][block - start:block - start + count] = f
                        arrays['labels'][block - start:block - start + count] = y
                        if not np.array_equal(arrays['features'][block - start:block - start + count], f) or not np.array_equal(arrays['labels'][block - start:block - start + count], y):
                            raise ValueError('Lossless packing comparison failed')
                        monitor.update(total=len(source), completed=block + count, unit='frames', phase='packing', current_file=source.records[track].audio_path)
                    cursor = end
            finally:
                for array in arrays.values():
                    array.flush()
                    array._mmap.close()
            for key in paths:
                os.replace(temporary[key], paths[key])
            item = dict(start=start, stop=stop, signature=signature, sources=identity,
                        **{key: dict(name=path.name, identity=file_identity(path), sha256=sha256(path)) for key, path in paths.items()})
            verify_shard(folder, item)
            atomic_json_save(item, receipt)
            monitor.event('shard_complete', shard=ordinal, frames=stop - start)
        shards.append({key: value for key, value in item.items() if key not in ('sources', 'signature')})
        monitor.update(total=len(source), completed=stop, unit='frames')
    if source_identities(source) != identity:
        raise ValueError('Sources changed during packing')
    manifest = dict(version=1, signature=signature, sources=identity, offsets=source._offsets,
                    records=[dict(group_id=r.group_id, audio_path=r.audio_path) for r in source.records],
                    shard_bytes=shard_bytes, frames=len(source), shards=shards)
    atomic_json_save(manifest, manifest_path)
    return manifest_path


class PackedDataset(Dataset):
    def __init__(self, source, path, *, max_bytes=2 * 2**30):
        self.source, self.path = source, Path(path)
        self.split, self.group_ids = source.split, source.group_ids
        self.manifest_identity = file_identity(path)
        self.manifest = read_json_snapshot(path)
        self.max_bytes = max_bytes
        self.cache, self.mapped = OrderedDict(), 0
        self.stats = dict(hits=0, misses=0, file_loads=0, evictions=0, peak_mapped_bytes=0)
        self.checkpoint_signature = source.checkpoint_signature
        if self.manifest['version'] != 1 or self.manifest['frames'] != len(source) or self.manifest['offsets'] != source._offsets:
            raise ValueError('Packed manifest dimensions changed')
        self.assert_unchanged()
        for item in self.manifest['shards']:
            verify_shard(self.path.parent, item)

    def __len__(self):
        return self.manifest['frames']

    def assert_unchanged(self):
        self.close()
        if file_identity(self.path) != self.manifest_identity:
            raise ValueError('Packed manifest changed')
        self.source.assert_unchanged()
        if self.manifest['signature'] != self.source.checkpoint_signature or self.manifest['sources'] != source_identities(self.source):
            raise ValueError('Packed source identities changed')
        for item in self.manifest['shards']:
            for key in ('features', 'labels'):
                if file_identity(self.path.parent / item[key]['name']) != item[key]['identity']:
                    raise ValueError('Packed shard changed')

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        if file_identity(self.path) != self.manifest_identity:
            raise ValueError('Packed manifest changed during iteration')
        requests, tracks = {}, set()
        stops = [s['stop'] for s in self.manifest['shards']]
        for position, index in enumerate(indices):
            if type(index) is not int or not 0 <= index < len(self):
                raise IndexError(index)
            track = bisect.bisect_right(self.source._offsets, index) - 1
            tracks.add(track)
            requests.setdefault(bisect.bisect_right(stops, index), []).append((position, index))
        for track in tracks:
            r, original = self.source.records[track], self.manifest['sources'][track]
            current = dict(audio=file_identity(r.audio_path), labels=file_identity(r.labels_path),
                           annotation=file_identity(self.source._annotations[track]['path']),
                           features=file_identity(feature_cache_path(r.audio_path, self.source.cache_dir, self.source.config)))
            if current != original:
                raise ValueError('Packed source changed during iteration')
        results = [None] * len(indices)
        for ordinal, group in requests.items():
            item = self.manifest['shards'][ordinal]
            for key in ('features', 'labels'):
                if file_identity(self.path.parent / item[key]['name']) != item[key]['identity']:
                    raise ValueError('Packed shard changed during iteration')
            if ordinal not in self.cache:
                self.stats['misses'] += 1
                size = (item['stop'] - item['start']) * 1072
                if size > self.max_bytes:
                    raise ValueError('Shard exceeds mmap budget')
                while self.cache and self.mapped + size > self.max_bytes:
                    _, (old, count) = self.cache.popitem(last=False)
                    for array in old:
                        array._mmap.close()
                    self.mapped -= count
                    self.stats['evictions'] += 1
                arrays = tuple(np.load(self.path.parent / item[key]['name'], mmap_mode='r', allow_pickle=False) for key in ('features', 'labels'))
                self.cache[ordinal] = (arrays, size)
                self.mapped += size
                self.stats['file_loads'] += 2
            else:
                self.stats['hits'] += 1
            self.cache.move_to_end(ordinal)
            arrays, _ = self.cache[ordinal]
            self.stats['peak_mapped_bytes'] = max(self.stats['peak_mapped_bytes'], self.mapped)
            for position, index in group:
                row = index - item['start']
                results[position] = (torch.from_numpy(arrays[0][row].copy()).unsqueeze(0), torch.from_numpy(arrays[1][row].copy()))
        return results

    def close(self):
        for arrays, _ in self.cache.values():
            for array in arrays:
                array._mmap.close()
        self.cache.clear()
        self.mapped = 0

    def __del__(self):
        if hasattr(self, 'cache'):
            self.close()
