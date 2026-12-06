"""Conservative Guitar Pro -> quantized MIDI -> aligned MIDI event proof.

No pitch-to-fret inference, DTW, nearest-time assignment or invented note events.
Unsupported encodings stop that whole item and every derived amplifier version.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import io
import math


class AnnotationError(ValueError):
    def __init__(self, reason, detail=''):
        self.reason = reason
        super().__init__(reason + (': ' + detail if detail else ''))


def midi_notes(payload):
    import mido
    midi = mido.MidiFile(file=io.BytesIO(payload))
    if midi.type == 2:
        raise AnnotationError('asynchronous_midi')
    ticks = 0
    seconds = 0.
    tempo = 500000
    active = {}
    notes = []
    for message in mido.merge_tracks(midi.tracks):
        seconds += mido.tick2second(message.time, midi.ticks_per_beat, tempo)
        ticks += message.time
        if message.type == 'set_tempo':
            if message.tempo <= 0:
                raise AnnotationError('invalid_tempo')
            tempo = message.tempo
        if message.type not in ('note_on', 'note_off'):
            continue
        key = (message.channel, message.note)
        if message.type == 'note_on' and message.velocity > 0:
            if key in active:
                raise AnnotationError('overlapping_midi_same_pitch', str(key))
            active[key] = (ticks, seconds)
        else:
            if key not in active:
                raise AnnotationError('orphan_midi_note_off', str(key))
            start, onset = active.pop(key)
            if seconds <= onset:
                raise AnnotationError('nonpositive_midi_duration')
            notes.append(dict(pitch=message.note, channel=message.channel,
                              onset_q=Fraction(start, midi.ticks_per_beat), onset=onset, offset=seconds))
    if active:
        raise AnnotationError('unterminated_midi_notes')
    return sorted(notes, key=lambda n: (n['onset_q'], n['pitch'], n['channel']))


def score_notes(payload):
    import guitarpro
    song = guitarpro.parse(io.BytesIO(payload))
    tracks = [t for t in song.tracks if any(b.notes for m in t.measures for v in m.voices for b in v.beats)]
    if len(tracks) != 1:
        raise AnnotationError('multiple_or_empty_score_tracks', str(len(tracks)))
    track = tracks[0]
    tuning = {s.number: s.value for s in track.strings}
    if set(tuning) != set(range(1, 7)) or track.isPercussionTrack:
        raise AnnotationError('unsupported_score_strings')
    if any(h.isRepeatOpen or h.repeatClose >= 0 or h.repeatAlternative or h.direction or h.fromDirection
           for h in song.measureHeaders):
        raise AnnotationError('score_repeat_requires_verified_expansion')
    notes = []
    previous = {}
    for measure in track.measures:
        sounding = [v for v in measure.voices if any(b.notes for b in v.beats)]
        if len(sounding) > 1:
            raise AnnotationError('multiple_score_voices')
        for voice in sounding:
            for beat in voice.beats:
                for note in beat.notes:
                    if note.type.name not in ('normal', 'tie'):
                        raise AnnotationError('unsupported_score_note_type', note.type.name)
                    if note.effect.grace or note.effect.trill or note.effect.tremoloPicking:
                        raise AnnotationError('score_ornament_requires_event_expansion')
                    if note.effect.harmonic:
                        raise AnnotationError('score_harmonic_requires_verified_pitch_encoding')
                    if not 0 <= note.value <= 24:
                        raise AnnotationError('unsupported_fret', str(note.value))
                    start = Fraction(beat.start - 960, 960)
                    end = start + Fraction(beat.duration.time, 960)
                    if note.type.name == 'tie':
                        old = previous.get(note.string)
                        if old is None or old['end_q'] != start:
                            raise AnnotationError('unresolved_score_tie')
                        old['end_q'] = end
                        continue
                    value = dict(onset_q=start, end_q=end, string=note.string, fret=note.value,
                                 pitch=tuning[note.string] + note.value + track.offset)
                    notes.append(value)
                    previous[note.string] = value
    if not notes:
        raise AnnotationError('empty_score')
    return sorted(notes, key=lambda n: (n['onset_q'], n['pitch'], n['string'])), tuning


def prove_correspondence(score, quantized, aligned):
    """Require exact score event ownership, then a per-pitch order bijection."""
    owners = defaultdict(list)
    for note in score:
        owners[(note['pitch'], note['onset_q'])].append(note)
    if any(len(v) != 1 for v in owners.values()):
        raise AnnotationError('ambiguous_score_unison_ownership')
    qkeys = [(n['pitch'], n['onset_q']) for n in quantized]
    if Counter(qkeys) != Counter({k: 1 for k in owners}):
        raise AnnotationError('score_quantized_events_differ',
                              f'score={len(score)}, MIDI={len(quantized)}')
    source_by_pitch, aligned_by_pitch = defaultdict(list), defaultdict(list)
    for q in quantized:
        source_by_pitch[q['pitch']].append(q)
    for a in aligned:
        aligned_by_pitch[a['pitch']].append(a)
    if {p: len(v) for p, v in source_by_pitch.items()} != {p: len(v) for p, v in aligned_by_pitch.items()}:
        raise AnnotationError('aligned_event_bijection_missing',
                              f'quantized={len(quantized)}, aligned={len(aligned)}')
    result = []
    for pitch, original in source_by_pitch.items():
        matches = aligned_by_pitch[pitch]
        if any(a['onset'] >= b['onset'] for a, b in zip(matches, matches[1:])):
            raise AnnotationError('ambiguous_aligned_same_pitch_order')
        for q, a in zip(original, matches):
            owner = owners[(pitch, q['onset_q'])][0]
            result.append(dict(string=owner['string'], fret=owner['fret'], pitch=pitch,
                               score_onset_q=str(owner['onset_q']), onset=a['onset'], offset=a['offset']))
    # A string cannot encode two different positions at once. No arbitrary winner.
    result.sort(key=lambda n: (n['string'], n['onset']))
    for a, b in zip(result, result[1:]):
        if a['string'] == b['string'] and a['offset'] > b['onset'] + 1e-10 and a['fret'] != b['fret']:
            raise AnnotationError('aligned_string_fret_conflict')
    if any(not math.isfinite(n['onset'] + n['offset']) or n['onset'] < 0 for n in result):
        raise AnnotationError('invalid_aligned_time')
    return sorted(result, key=lambda n: (n['onset'], n['string']))


def audit_payloads(gp5, quantized, aligned):
    score, tuning = score_notes(gp5)
    q = midi_notes(quantized)
    a = midi_notes(aligned)
    return prove_correspondence(score, q, a), tuning, score
