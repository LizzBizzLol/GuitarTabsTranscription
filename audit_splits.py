"""Read-only cross-chunk split audit, including partially prepared manifests."""
import argparse
from collections import Counter
from pathlib import Path

from audio_utils import atomic_json_save
from dataset import split_for_group
from experiment_runner import load_config, stage_logs
from process_monitor import Monitor, read_json_snapshot


def audit(config, monitor):
    chunks = [c for c in config['chunks'] if c['enabled']]
    monitor.update(total=len(chunks), unit='stages')
    memberships, summaries = {}, []
    aliases = config.get('group_aliases', {})
    for index, chunk in enumerate(chunks):
        monitor.update(current_file=chunk['verification'])
        report = read_json_snapshot(chunk['verification'])
        if not report.get('complete'):
            raise ValueError(f"Incomplete verification: {chunk['id']}")
        review_path = Path(config['root']) / 'reviews' / chunk['id'] / 'rejections.json'
        review = read_json_snapshot(review_path)
        if not review.get('complete'):
            raise ValueError(f"Incomplete annotation review: {chunk['id']}")
        for source, target in review['suggested_group_aliases'].items():
            if aliases.get(source) != target:
                raise ValueError(f"Unresolved duplicate group: {source}")
        expected = {}
        for track in report['tracks']:
            group = aliases.get(track['group_id'], track['group_id'])
            split = split_for_group(group, config['seed'])
            expected[track['audio']['path']] = (group, split)
            memberships.setdefault(group, set()).add(split)
        manifest_path = Path(chunk['manifest'])
        prepared = 0
        complete = False
        if manifest_path.exists():
            manifest = read_json_snapshot(manifest_path)
            complete = manifest.get('complete', False)
            for record in manifest['records']:
                if expected.get(record['audio_path']) != (record['group_id'], record['split']):
                    raise ValueError(f"Manifest split mismatch: {record['audio_path']}")
                prepared += 1
            if complete and prepared != len(expected):
                raise ValueError(f"Incomplete records: {chunk['id']}")
        summaries.append(dict(chunk=chunk['id'], eligible=len(expected),
                              prepared_snapshot=prepared, manifest_complete_snapshot=complete,
                              split_tracks=dict(Counter(s for _, s in expected.values()))))
        monitor.update(completed=index + 1, last_success=chunk['id'])
    if any(len(splits) != 1 for splits in memberships.values()):
        raise ValueError('Cross-chunk group leakage')
    result = dict(complete=True, seed=config['seed'], chunks=summaries,
                  canonical_groups=len(memberships), leakage_groups=0,
                  scope='Verified tracks and exact-duplicate aliases; partial manifests checked as snapshots')
    atomic_json_save(result, Path(config['root']) / 'audits' / 'splits.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='training_config.json')
    args = parser.parse_args()
    config = load_config(args.config)
    directory = Path(config['root']) / 'monitors' / 'split_audit' / 'all'
    directory.mkdir(parents=True, exist_ok=True)
    with stage_logs(directory):
        with Monitor(directory, 'split_audit') as monitor:
            print(audit(config, monitor))
