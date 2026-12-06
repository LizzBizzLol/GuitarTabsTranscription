"""Seal the existing GuitarSet performer fold as read-only sequence training inputs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from goat_stage.common import CONFIG, digest, pin, read
from .mel_cache import save_array


def prepare(root, out):
    source = root / 'guitarset/prepared_precision_v2/manifest.json'
    split_path = root / 'weekly/real_audio_20261018/performer_protocol.json'
    manifest = read(source)
    protocol = read(split_path)
    records = manifest['records']
    if (not manifest['complete'] or len(records) != 357 or
            [r['audio_path'] for r in records] != protocol['record_ids']):
        raise ValueError('Prepared GuitarSet records and performer protocol disagree')
    fold = protocol['folds'][0]
    if (fold['fold'], fold['val_performer'], fold['test_performer']) != (0, '01', '00'):
        raise ValueError('Existing fold 00 changed')
    if manifest['audio_config'] != dict(sample_rate=16000, n_fft=2048, hop_length=256, n_mels=256):
        raise ValueError('Expected the same 16 ms Log-Mel grid as GOAT')
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'sequence_cache'
    cache.mkdir(exist_ok=True)
    identity = dict(dataset='GuitarSet', source=str(source), source_sha256=digest(source),
                    split=str(split_path), split_sha256=digest(split_path), fold=0,
                    converter_sha256=digest(__file__), label_order=[1, 2, 3, 4, 5, 6])
    pin(cache / 'registration.json', identity)
    cached = []
    members = set()
    duplicate_groups = {}
    for role, ids in fold['parts'].items():
        for idx in ids:
            raw = records[idx]
            performer = raw['performer_id']
            expected = 'val' if performer == '01' else 'test' if performer == '00' else 'train'
            group = protocol['duplicate_ids'][idx]
            if idx in members or role != expected or duplicate_groups.setdefault(group, role) != role:
                raise ValueError('Performer, track or duplicate crosses a split')
            members.add(idx)
            item = Path(raw['audio_path']).stem
            folder = cache / item
            receipt = folder / 'record.json'
            row = dict(item=item, version='mono_mic', group=raw['group_id'], performer=performer,
                       split=role, frames=raw['frames'], audio=raw['audio_path'],
                       source_features_sha256=raw['features']['sha256'], source_labels_sha256=raw['labels']['sha256'])
            for key in ('features', 'labels'):
                if digest(raw[key]['path']) != raw[key]['sha256']:
                    raise ValueError('Prepared GuitarSet tensor changed: ' + raw[key]['path'])
            if receipt.exists():
                previous = read(receipt)
                if any(previous[k] != v for k, v in row.items()):
                    raise ValueError('Cached record identity changed')
                for key in ('features', 'labels', 'mask'):
                    if digest(previous[key]) != previous[key + '_sha256']:
                        raise ValueError('Converted GuitarSet tensor changed')
                cached.append(previous)
                continue
            features = torch.load(raw['features']['path'], weights_only=True, map_location='cpu', mmap=True)
            targets = torch.load(raw['labels']['path'], weights_only=True, map_location='cpu', mmap=True)
            labels = targets['labels']
            if (features.shape != (raw['frames'], 256) or features.dtype != torch.float32 or
                    labels.shape != (raw['frames'], 6) or targets['string_order'] != [6, 5, 4, 3, 2, 1] or
                    targets['tuning'] != [40, 45, 50, 55, 59, 64] or targets['silence_class'] != 25 or
                    not torch.isfinite(features).all() or not ((labels >= 0) & (labels <= 25)).all()):
                raise ValueError('Unexpected GuitarSet features or tablature contract')
            for key, array in (('features', features.numpy()), ('labels', labels.flip(-1).numpy().astype(np.uint8)),
                               ('mask', np.ones(labels.shape, dtype=np.bool_))):
                path = folder / (key + '.npy')
                save_array(path, array)
                row.update({key: str(path), key + '_sha256': digest(path)})
            pin(receipt, row)
            cached.append(row)
    if len(members) + len(fold['excluded']) != len(records):
        raise ValueError('Unaccounted GuitarSet recordings')
    for role, expected in (('train', 238), ('val', 60), ('test', 59)):
        if sum(r['split'] == role for r in cached) != expected:
            raise ValueError('Unexpected fold size: ' + role)
    pin(cache / 'manifest.json', dict(identity=identity, records=cached, composition_overlap=fold['composition_overlap'],
         excluded=fold['excluded'], quarantined=manifest['rejected']))
    return cache / 'manifest.json'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment_id')
    args = parser.parse_args()
    if not args.experiment_id.startswith('guitarset_e2e_') or not args.experiment_id.replace('_', '').isalnum():
        parser.error('Expected a guitarset_e2e_ experiment ID')
    root = Path(read(CONFIG)['data_root'])
    torch.set_num_threads(2)
    print(prepare(root, root / 'guitarset' / args.experiment_id))


if __name__ == '__main__':
    main()
