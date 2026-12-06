import unittest
from fractions import Fraction as F
from goat_stage.reconciliation.masked_compiler import compile_masked


def score(notes):
    return dict(tracks=[dict(tuning={i:40+i*5 for i in range(1,7)},percussion=False)],
                repeat_headers=0,unsupported_positions=[],events=notes)


def n(q=0,p=64,s=1,f=0,kind='normal'):
    return dict(quarter=str(q),pitch=p,string=s,fret=f,type=kind,effects=[])


def e(i,on,time,p=64,q=0):
    return dict(id=i,on=on,time=F(time),pitch=p,channel=0,quarter=F(q))


class MaskedCompilerTests(unittest.TestCase):
    def test_missing_event_masks_whole_source_string_not_silence(self):
        labels,mask,meta=compile_masked(score([n()]),[e(0,True,0)],[],10)
        self.assertTrue((labels[:,0]==255).all())
        self.assertFalse(mask[:,0].any())
        self.assertTrue(mask[:,1:].all())
        self.assertEqual(meta['coverage']['verified_string_frames'],50)

    def test_dead_is_local_unknown_not_fret_zero(self):
        labels,mask,_=compile_masked(score([n(kind='dead')]),[e(0,True,0)],
                                   [e(1,True,F(2,125)),e(2,False,F(4,125))],4)
        self.assertEqual(labels[:,0].tolist(),[25,255,25,25])
        self.assertEqual(mask[:,0].tolist(),[True,False,True,True])

    def test_conflict_only_masks_actual_target_frame(self):
        ns=[n(),n(q=1,p=65,f=1)]
        q=[e(0,True,0),e(1,True,1,p=65,q=1)]
        a=[e(2,True,0),e(3,True,F(1,100),p=65),e(4,False,F(2,100)),e(5,False,F(3,100),p=65)]
        labels,mask,_=compile_masked(score(ns),q,a,3)
        self.assertEqual(labels[:,0].tolist(),[0,255,25])
        self.assertFalse(mask[1,0])

    def test_missing_pitch_on_multiple_gp_strings_masks_both(self):
        ns=[n(),n(q=1,s=2,f=5)]
        q=[e(0,True,0),e(1,True,1,q=1)]
        labels,mask,_=compile_masked(score(ns),q,[],3)
        self.assertFalse(mask[:,:2].any())
        self.assertTrue(mask[:,2:].all())

    def test_unknown_added_pitch_masks_all_strings(self):
        labels,mask,_=compile_masked(score([]),[],[e(1,True,0,p=77),e(2,False,1,p=77)],64)
        self.assertFalse(mask.any())
        self.assertTrue((labels==255).all())

    def test_no_ambiguity_preserves_active_and_silence(self):
        labels,mask,meta=compile_masked(score([n()]),[e(0,True,0)],
                                      [e(1,True,0),e(2,False,F(2,125))],3)
        self.assertTrue(mask.all())
        self.assertEqual(labels[:,0].tolist(),[0,25,25])
        self.assertEqual(meta['coverage']['active_string_frames'],1)


if __name__=='__main__':
    unittest.main()
