"""Lossless event evidence. This diagnostic never admits data or repairs labels."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import io
from pathlib import Path
import sys

from audio_utils import atomic_json_save
from experiment_runner import stage_logs
from process_monitor import Monitor
from workflow_lock import waiting_workflow_lease
from goat_stage.common import CONFIG, digest, pin, read, resource_check


def midi_events(payload):
    import mido
    midi = mido.MidiFile(file=io.BytesIO(payload))
    if midi.type == 2:
        raise ValueError('Asynchronous MIDI is not supported')
    ticks, seconds, tempo = 0, Fraction(0), 500000
    events, ons, active, collisions, orphan = [], [], defaultdict(list), [], []
    closed = []
    for index, msg in enumerate(mido.merge_tracks(midi.tracks)):
        ticks += msg.time
        seconds += Fraction(msg.time * tempo, midi.ticks_per_beat * 1000000)
        if msg.type == 'set_tempo':
            if msg.tempo <= 0:
                raise ValueError('Nonpositive MIDI tempo')
            tempo = msg.tempo
        if msg.type not in ('note_on', 'note_off'):
            continue
        is_on = msg.type == 'note_on' and msg.velocity > 0
        event = dict(id=index, tick=ticks, quarter=str(Fraction(ticks, midi.ticks_per_beat)),
                     seconds=float(seconds), pitch=msg.note, channel=msg.channel,
                     kind='on' if is_on else 'off', velocity=msg.velocity)
        events.append(event)
        key = (msg.channel, msg.note)
        if is_on:
            if active[key]:
                collisions.append(dict(new=event, active_on_ids=list(active[key])))
            active[key].append(index)
            ons.append(event)
        elif not active[key]:
            orphan.append(event)
        elif len(active[key]) == 1:
            closed.append(dict(off_id=index, possible_on_ids=active.pop(key)))
        else:
            # Retain all possibilities, rather than silently imposing FIFO/LIFO.
            closed.append(dict(off_id=index, possible_on_ids=list(active[key])))
            active[key] = [('unresolved', tuple(active[key]), index)] * (len(active[key])-1)
    return dict(ticks_per_beat=midi.ticks_per_beat, events=events, note_ons=ons,
                pitch_counts=dict(Counter(e['pitch'] for e in ons)),
                collisions=collisions, orphan_offs=orphan,
                unterminated={str(k): v for k, v in active.items() if v},
                off_correspondence=closed)


def score_events(payload):
    import guitarpro
    song = guitarpro.parse(io.BytesIO(payload))
    events, tracks, effects, unsupported = [], [], Counter(), []
    for ti, track in enumerate(song.tracks):
        tuning = {s.number: s.value for s in track.strings}
        sounding = any(b.notes for m in track.measures for v in m.voices for b in v.beats)
        if not sounding:
            continue
        tracks.append(dict(index=ti, tuning=tuning, offset=track.offset,
                           percussion=track.isPercussionTrack))
        for mi, measure in enumerate(track.measures):
            for vi, voice in enumerate(measure.voices):
                for bi, beat in enumerate(voice.beats):
                    for ni, note in enumerate(beat.notes):
                        fx = note.effect
                        flags = [name for name in ('grace', 'trill', 'tremoloPicking', 'harmonic', 'bend', 'slides', 'letRing')
                                 if getattr(fx, name)]
                        effects.update(flags)
                        valid = note.string in tuning and 0 <= note.value <= 24
                        if not valid:
                            unsupported.append(dict(string=note.string, fret=note.value))
                        events.append(dict(id=f'{ti}:{mi}:{vi}:{bi}:{ni}',
                                           type=note.type.name, string=note.string, fret=note.value,
                                           quarter=str(Fraction(beat.start-960, 960)),
                                           end_quarter=str(Fraction(beat.start-960+beat.duration.time, 960)),
                                           pitch=tuning.get(note.string, 0)+note.value+track.offset,
                                           effects=flags, valid_position=valid))
    return dict(events=events, tracks=tracks, note_types=dict(Counter(e['type'] for e in events)),
                effects=dict(effects), unsupported_positions=unsupported,
                repeat_headers=sum(bool(h.isRepeatOpen or h.repeatClose >= 0 or h.repeatAlternative
                                        or h.direction or h.fromDirection) for h in song.measureHeaders))


def compare(score, quantized, aligned):
    owners = defaultdict(list)
    for e in score['events']:
        if e['type'] != 'tie':
            owners[(e['pitch'], e['quarter'])].append(e)
    qgroups = defaultdict(list)
    for e in quantized['note_ons']:
        qgroups[(e['pitch'], e['quarter'])].append(e)
    missing, extra, ambiguous, matched = [], [], [], []
    for key in owners.keys() | qgroups.keys():
        gp, qs = owners[key], qgroups[key]
        if len(gp) == len(qs) == 1:
            matched.append(dict(score_id=gp[0]['id'], midi_id=qs[0]['id'], type=gp[0]['type']))
        elif not qs:
            missing.extend(e['id'] for e in gp)
        elif not gp:
            extra.extend(e['id'] for e in qs)
        else:
            ambiguous.append(dict(pitch=key[0], quarter=key[1],
                                  score_ids=[e['id'] for e in gp], midi_ids=[e['id'] for e in qs]))
    qp = Counter(e['pitch'] for e in quantized['note_ons'])
    ap = Counter(e['pitch'] for e in aligned['note_ons'])
    lost, added = qp-ap, ap-qp
    same_onset = defaultdict(list)
    for e in aligned['note_ons']:
        same_onset[(e['pitch'], e['tick'])].append(e['id'])
    return dict(gp_to_quantized_unique=len(matched), matched_types=dict(Counter(e['type'] for e in matched)),
                missing_score_ids=missing, extra_quantized_ids=extra, ambiguous_gp_owners=ambiguous,
                aligned_missing_pitch_counts=dict(lost), aligned_extra_pitch_counts=dict(added),
                aligned_count_bijection_possible=not lost and not added,
                aligned_same_pitch_onset_collisions=[dict(pitch=k[0], tick=k[1], ids=v)
                                                    for k, v in same_onset.items() if len(v)>1],
                caveat='Equal pitch counts/order are not an event identity proof. Dead flags retained, not converted to silence or fret labels.')


def run(config, monitor):
    sys.path.insert(0, config['dependencies'])
    root = Path(config['data_root'])
    folder = root / 'goat' / config['experiment_id']
    source = root / 'goat/source_v1/GOAT'
    out = folder / 'reconciliation_v2'
    out.mkdir(exist_ok=True)
    pin(out/'registration.json', dict(prior_registration_sha256=digest(folder/'registration.json'),
                                     audit_code_sha256=digest(__file__), purpose='CPU lossless annotation evidence only'))
    with (source/'metadata.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    results = []
    for i, row in enumerate(rows):
        resource_check(monitor, folder, config)
        paths = {key: source/'data'/row['item']/Path(row[key]).name for key in
                 ('gp5_path', 'unaligned_midi_path', 'finealigned_midi_path') if row[key]}
        identity = {k: digest(p) for k,p in paths.items()}
        receipt = out/'items'/(row['item']+'.json')
        if receipt.exists():
            result = read(receipt)
            if result['source_hashes'] != identity:
                raise ValueError('Reconciliation source changed: '+row['item'])
        else:
            score = score_events(paths['gp5_path'].read_bytes())
            q = midi_events(paths['unaligned_midi_path'].read_bytes())
            a = midi_events(paths['finealigned_midi_path'].read_bytes()) if 'finealigned_midi_path' in paths else None
            result = dict(item=row['item'], split=row['split'], player=row['player'], source_hashes=identity,
                          score=score, quantized=q, aligned=a,
                          comparison=compare(score,q,a) if a else None, admitted=False)
            atomic_json_save(result, receipt)
        results.append(result)
        monitor.update(phase='Lossless GP and MIDI event reconciliation', completed=i+1, total=len(rows),
                       unit='items', current_file=row['item'])
    aligned = [r for r in results if r['aligned']]
    summary = dict(complete=True, items=len(results), aligned_items=len(aligned), admitted=False,
                   gpu_seconds=0, code_changed=False,
                   count_bijection_possible=sum(r['comparison']['aligned_count_bijection_possible'] for r in aligned),
                   missing_aligned_events=sum(sum(r['comparison']['aligned_missing_pitch_counts'].values()) for r in aligned),
                   extra_aligned_events=sum(sum(r['comparison']['aligned_extra_pitch_counts'].values()) for r in aligned),
                   test=[dict(item=r['item'], score_types=r['score']['note_types'], effects=r['score']['effects'],
                              comparison=r['comparison'], quantized_onsets=len(r['quantized']['note_ons']),
                              aligned_onsets=len(r['aligned']['note_ons']),
                              aligned_collisions=len(r['aligned']['collisions'])) for r in results if r['split']=='test'])
    atomic_json_save(summary, out/'report.json')
    print({k:v for k,v in summary.items() if k!='test'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    config=read(CONFIG)
    directory=Path(config['data_root'])/'monitors/goat_mamba/reconciliation_v2'
    with Monitor(directory,'goat_event_reconciliation') as monitor, stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_event_reconciliation',monitor):
            run(config,monitor)


if __name__=='__main__':
    main()
