"""CPU-only evidence for a blocked GOAT admission, not a training manifest."""
import csv
import io
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

from audio_utils import atomic_json_save
from experiment_runner import stage_logs
from process_monitor import Monitor
from workflow_lock import waiting_workflow_lease
from goat_stage.common import CONFIG, digest, read, resource_check
from goat_stage.prepare import decode_audio


def run(config, monitor):
    sys.path.insert(0, config['dependencies'])
    import guitarpro
    import mido
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import soundfile as sf

    root = Path(config['data_root'])
    folder = root / 'goat' / config['experiment_id']
    source = root / 'goat/source_v1'
    admission = read(folder / 'data_admission.json')
    if admission['admitted']:
        raise ValueError('This diagnostic is restricted to blocked data admission')
    report = read(folder / 'annotation_audit.json')
    candidates = [read(folder / 'items' / r['item'] / 'annotation.json')
                  for r in report['candidates_metadata']]
    audio = decode_audio(candidates, source, folder, monitor, config)
    out = folder / 'admission_review'
    out.mkdir(exist_ok=True)
    rows = list(csv.DictReader((source / 'GOAT/metadata.csv').open(encoding='utf-8-sig', newline='')))
    failures = {r['item']: r for r in report['quarantine']}
    evidence = []
    for row in rows:
        if row['split'] != 'test':
            continue
        item = row['item']
        directory = source / 'GOAT/data' / item
        song = guitarpro.parse(str(directory / Path(row['gp5_path']).name))
        types = Counter(n.type.name for t in song.tracks for m in t.measures
                        for v in m.voices for b in v.beats for n in b.notes)
        midi_counts = {}
        for key in ('unaligned_midi_path', 'finealigned_midi_path'):
            midi = mido.MidiFile(str(directory / Path(row[key]).name))
            midi_counts[key] = sum(msg.type == 'note_on' and msg.velocity > 0
                                   for track in midi.tracks for msg in track)
        evidence.append(dict(item=item, player=row['player'], score_note_types=dict(types),
                             note_on_counts=midi_counts, first_rejection=failures[item]))
        resource_check(monitor, folder, config)
    images = []
    for record in candidates[:2]:
        path = source / record['paths']['di_audio_path']
        start = max(0., min(n['onset'] for n in record['notes']) - .5)
        with sf.SoundFile(path) as stream:
            stream.seek(round(start * stream.samplerate))
            samples = stream.read(round(8 * stream.samplerate), dtype='float32')
            sr = stream.samplerate
        end = start + len(samples)/sr
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                                 gridspec_kw={'height_ratios': [1, 2]})
        stride = max(1, len(samples)//12000)
        axes[0].plot(start + np.arange(0, len(samples), stride)/sr, samples[::stride], linewidth=.5, color='#306e85')
        axes[0].set_ylabel('DI amplitude', fontsize=11)
        axes[0].set_title(record['item'] + ': candidate annotation, not admitted for training', fontsize=12)
        for note in record['notes']:
            if note['offset'] <= start or note['onset'] >= end:
                continue
            left, right = max(start, note['onset']), min(end, note['offset'])
            axes[1].broken_barh([(left, right-left)], (note['string']-.3, .6), facecolors='#5f9175')
            if right-left > .1:
                axes[1].text((left+right)/2, note['string'], str(note['fret']), ha='center', va='center', fontsize=11)
        axes[1].set_yticks(range(1, 7))
        axes[1].set_ylim(6.6, .4)
        axes[1].set_xlim(start, end)
        axes[1].set_ylabel('GP string (1 = highest)', fontsize=11)
        axes[1].set_xlabel('Aligned time (seconds); numbers = GP frets', fontsize=11)
        for axis in axes:
            axis.tick_params(labelsize=11)
            axis.grid(alpha=.2)
        fig.tight_layout()
        png = out / (record['item'] + '_overlay.png')
        fig.savefig(png, dpi=150)
        plt.close(fig)
        wav = out / (record['item'] + '_excerpt.wav')
        sf.write(wav, samples, sr, subtype='PCM_16')
        images.append(dict(item=record['item'], png=str(png), wav=str(wav),
                           start_seconds=start, end_seconds=end,
                           note_source=str(folder / 'items' / record['item'] / 'annotation.json'),
                           audio_source=str(path)))
    result = dict(created_at=datetime.now(timezone(timedelta(hours=5))).isoformat(),
                  admitted=False, training_started=False, gpu_hours_used=0,
                  test_evidence=evidence, candidate_audio_decoded=len(audio), examples=images,
                  caveat='First rejection only; converter limitations are not proof of dataset corruption. '
                         'No Test metric, pitch-to-string inference, quantized timing substitution or silent label repair.')
    atomic_json_save(result, out / 'evidence.json')
    sources = [CONFIG, Path(__file__), folder/'registration.json', folder/'archive_identity.json',
               folder/'archive_verified.json', folder/'annotation_audit.json', folder/'data_admission.json',
               folder/'audio_verified.json', out/'evidence.json']
    atomic_json_save(dict(files=[dict(path=str(p), sha256=digest(p)) for p in sources]), out/'sources.json')
    monitor.update(phase='Blocked admission evidence saved', completed=7, total=7, unit='Test items')
    print(dict(admitted=False, candidate_audio_decoded=len(audio), test_items_reviewed=len(evidence)))


def main():
    config = read(CONFIG)
    directory = Path(config['data_root']) / 'monitors/goat_mamba/review'
    with Monitor(directory, 'goat_admission_review') as monitor, stage_logs(directory):
        with waiting_workflow_lease(config['data_root'], 'goat_admission_review', monitor):
            run(config, monitor)


if __name__ == '__main__':
    main()
