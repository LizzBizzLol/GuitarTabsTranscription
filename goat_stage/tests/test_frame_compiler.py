import io
import sys
import unittest
from fractions import Fraction as F

from goat_stage.common import CONFIG,read
sys.path.insert(0,read(CONFIG)['dependencies'])
import mido
from goat_stage.annotations import AnnotationError
from goat_stage.reconciliation.frame_compiler import associate,compile_frames,invariant_components,timed_events


def e(i,on,t,pitch=64,channel=0,q=None):
    return dict(id=i,on=on,time=F(t),pitch=pitch,channel=channel,quarter=F(t if q is None else q))


def owner(string=1,fret=0,pitch=64,q=0):
    return dict(string=string,fret=fret,pitch=pitch,onset_q=F(q))


class FrameCompilerTests(unittest.TestCase):
    def test_overlap_same_position_is_pairing_invariant(self):
        events=[e(0,True,0),e(1,True,0),e(2,False,1),e(3,False,2)]
        intervals,count=invariant_components(events,{0:owner(),1:owner()})
        self.assertEqual(count,1)
        self.assertEqual((intervals[0]['start'],intervals[0]['end']),(0,2))

    def test_overlap_different_positions_rejected(self):
        events=[e(0,True,0),e(1,True,0),e(2,False,1),e(3,False,2)]
        with self.assertRaisesRegex(AnnotationError,'ambiguous_component_string_fret'):
            invariant_components(events,{0:owner(),1:owner(2,5)})

    def test_orphan_off_rejected(self):
        with self.assertRaisesRegex(AnnotationError,'orphan'):
            invariant_components([e(0,False,0)],{})

    def test_unterminated_rejected(self):
        with self.assertRaisesRegex(AnnotationError,'unterminated'):
            invariant_components([e(0,True,0)],{0:owner()})

    def test_gap_not_filled(self):
        events=[e(0,True,0),e(1,False,1),e(2,True,2),e(3,False,3)]
        intervals,_=invariant_components(events,{0:owner(),2:owner()})
        self.assertEqual(len(intervals),2)

    def test_exact_boundary_half_open(self):
        x=compile_frames([dict(string=1,fret=3,start=F(2,125),end=F(4,125))],4)
        self.assertEqual(x[:,0].tolist(),[25,3,25,25])

    def test_continuous_overlap_without_target_collision(self):
        intervals=[dict(string=1,fret=3,start=F(0),end=F(11,1000)),
                   dict(string=1,fret=4,start=F(10,1000),end=F(30,1000))]
        self.assertEqual(compile_frames(intervals,3)[:,0].tolist(),[3,4,25])

    def test_target_collision_rejected(self):
        intervals=[dict(string=1,fret=3,start=F(0),end=F(20,1000)),
                   dict(string=1,fret=4,start=F(10,1000),end=F(30,1000))]
        with self.assertRaisesRegex(AnnotationError,'conflicting_frame'):
            compile_frames(intervals,3)

    def test_same_fret_overlap_allowed(self):
        intervals=[dict(string=1,fret=3,start=F(0),end=F(20,1000)),
                   dict(string=1,fret=3,start=F(10,1000),end=F(30,1000))]
        self.assertEqual(compile_frames(intervals,3)[:,0].tolist(),[3,3,25])

    def test_source_owners_preserved(self):
        score=[owner(2,5)]
        result,_=associate(score,[e(0,True,0)],[e(9,True,2,q=2)])
        self.assertEqual(result[9]['string'],2)

    def test_missing_aligned_event_rejected(self):
        with self.assertRaisesRegex(AnnotationError,'bijection_missing'):
            associate([owner()],[e(0,True,0)],[])

    def test_reordered_distinct_source_onsets_rejected(self):
        score=[owner(q=0),owner(pitch=65,fret=1,q=1)]
        q=[e(0,True,0),e(1,True,1,pitch=65)]
        a=[e(2,True,2),e(3,True,1,pitch=65)]
        with self.assertRaisesRegex(AnnotationError,'order_crossing'):
            associate(score,q,a)

    def test_coincident_positions_must_be_identical(self):
        score=[owner(q=0),owner(2,5,q=1)]
        q=[e(0,True,0),e(1,True,1)]
        a=[e(2,True,2),e(3,True,2)]
        with self.assertRaisesRegex(AnnotationError,'owners_differ'):
            associate(score,q,a)

    def test_coincident_identical_positions(self):
        score=[owner(q=0),owner(q=1)]
        result,count=associate(score,[e(0,True,0),e(1,True,1)],[e(2,True,2),e(3,True,2)])
        self.assertEqual(count,1)
        self.assertEqual(len(result),2)

    def test_rational_tempo_and_zero_velocity_off(self):
        midi=mido.MidiFile(ticks_per_beat=480)
        midi.tracks.append(mido.MidiTrack([mido.Message('note_on',note=64,velocity=80),
            mido.MetaMessage('set_tempo',tempo=1000000,time=480),
            mido.Message('note_on',note=64,velocity=0,time=480)]))
        payload=io.BytesIO(); midi.save(file=payload)
        events=timed_events(payload.getvalue())
        self.assertEqual(events[-1]['time'],F(3,2))
        self.assertFalse(events[-1]['on'])


if __name__=='__main__':
    unittest.main()
