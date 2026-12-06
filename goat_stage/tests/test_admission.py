import io
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from goat_stage.common import CONFIG, ActiveBudget, pin, read, safe_member

sys.path.insert(0, read(CONFIG)['dependencies'])
import mido
from goat_stage.annotations import AnnotationError, midi_notes, prove_correspondence


def event(pitch=64, quarter=0, onset=0., offset=.4, string=1, fret=0):
    return dict(pitch=pitch, onset_q=Fraction(quarter), onset=onset, offset=offset,
                string=string, fret=fret)


class AdmissionTests(unittest.TestCase):
    def test_safe_archive_path(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(safe_member('GOAT/data/item_1/a.wav', root),
                             Path(root).resolve() / 'GOAT/data/item_1/a.wav')

    def test_unsafe_archive_paths(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ('../escape', '/absolute', 'C:/drive', 'a\\b', 'a/../../b'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    safe_member(name, root)

    def test_identity_cannot_change(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'identity.json'
            pin(path, {'seed': 42})
            pin(path, {'seed': 42})
            with self.assertRaises(ValueError):
                pin(path, {'seed': 43})

    def test_budget_admission_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'budget.json'
            budget = ActiveBudget(path)
            self.assertTrue(budget.admission(3600))
            self.assertFalse(budget.admission(66 * 3600))
            self.assertEqual(ActiveBudget(path).data['used_seconds'], 0)
            with self.assertRaises(ValueError):
                budget.admission(float('nan'))

    def test_budget_crash_requires_reconciliation(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'budget.json'
            pin(path, dict(used_seconds=1., limit_seconds=72*3600, active=True))
            with self.assertRaises(ValueError):
                ActiveBudget(path)

    def test_budget_exception_still_commits(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'budget.json'
            clock = iter((0., 1.)).__next__
            budget = ActiveBudget(path, clock=clock)
            with self.assertRaisesRegex(RuntimeError, 'fixture'):
                with budget.measure('fixture'):
                    raise RuntimeError('fixture')
            self.assertEqual(read(path)['used_seconds'], 1.)
            self.assertFalse(read(path)['active'])

    def test_string_fret_comes_from_score(self):
        score = [event(64, string=2, fret=5)]
        result = prove_correspondence(score, [event()], [event(onset=1., offset=2.)])
        self.assertEqual((result[0]['string'], result[0]['fret']), (2, 5))
        self.assertEqual(result[0]['onset'], 1.)

    def test_missing_aligned_note_rejected(self):
        with self.assertRaisesRegex(AnnotationError, 'aligned_event_bijection_missing'):
            prove_correspondence([event()], [event()], [])

    def test_unison_ownership_rejected(self):
        with self.assertRaisesRegex(AnnotationError, 'ambiguous_score_unison_ownership'):
            prove_correspondence([event(), event(string=2, fret=5)], [event(), event()], [event(), event()])

    def test_quantized_onset_must_match(self):
        with self.assertRaisesRegex(AnnotationError, 'score_quantized_events_differ'):
            prove_correspondence([event()], [event(quarter=1)], [event()])

    def test_same_pitch_repetitions_keep_order(self):
        score = [event(quarter=0), event(quarter=1)]
        aligned = [event(onset=1., offset=1.4), event(onset=2., offset=2.4)]
        result = prove_correspondence(score, score, aligned)
        self.assertEqual([n['onset'] for n in result], [1., 2.])

    def test_string_fret_conflict_rejected(self):
        score = [event(), event(pitch=65, quarter=1, fret=1)]
        aligned = [event(offset=2.), event(pitch=65, onset=1., offset=3.)]
        with self.assertRaisesRegex(AnnotationError, 'aligned_string_fret_conflict'):
            prove_correspondence(score, score, aligned)

    def test_two_strings_can_overlap(self):
        score = [event(), event(pitch=59, string=2)]
        self.assertEqual(len(prove_correspondence(score, score, score)), 2)

    def test_midi_tempo_boundaries(self):
        midi = mido.MidiFile(ticks_per_beat=480)
        midi.tracks.append(mido.MidiTrack([
            mido.Message('note_on', note=64, velocity=80, time=0),
            mido.MetaMessage('set_tempo', tempo=1000000, time=480),
            mido.Message('note_off', note=64, time=480)]))
        payload = io.BytesIO()
        midi.save(file=payload)
        note = midi_notes(payload.getvalue())[0]
        self.assertAlmostEqual(note['offset'], 1.5)
        self.assertEqual(note['onset_q'], Fraction(0))

    def test_midi_overlapping_pitch_rejected(self):
        midi = mido.MidiFile()
        midi.tracks.append(mido.MidiTrack([
            mido.Message('note_on', note=64, velocity=80),
            mido.Message('note_on', note=64, velocity=80, time=10)]))
        payload = io.BytesIO()
        midi.save(file=payload)
        with self.assertRaisesRegex(AnnotationError, 'overlapping_midi_same_pitch'):
            midi_notes(payload.getvalue())


if __name__ == '__main__':
    unittest.main()
