import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import test_infrastructure as fixtures
from guitarset_workflow import convert_note_midi, AnnotationError, identifiers, prepare_tracks
from dev_audio_examples import first_errors
from dev_lr_trial import train_trial_model
from dev_pilot import FrameSelection
from profile_workflow import tensor_digest
from workflow_lock import workflow_lease, waiting_workflow_lease
from process_monitor import Monitor


def annotation(notes=None, order=(5,3,1,4,2,0)):
    notes=notes or {}
    return {'annotations':[dict(namespace='note_midi',annotation_metadata={'data_source':str(i)},
        data=[dict(time=start,duration=duration,value=pitch) for start,duration,pitch in notes.get(i,[])]) for i in order]}


class Probe:
    def __init__(self, stop=False):
        self.stop=stop
    def stopping(self): return self.stop
    def update(self, **kwargs): pass
    def event(self, *args, **kwargs): pass


class NextStageTests(unittest.TestCase):
    def test_guitarset_string_order_rounding_boundaries_merge(self):
        y,overlap=convert_note_midi(annotation({0:[(0,.032,40.49),(.016,.032,40.1)],5:[(.032,.016,88)]}),5,.064)
        self.assertEqual(y[:,0].tolist(),[0,0,0,25,25])
        self.assertEqual(y[:,5].tolist(),[25,25,24,25,25])
        self.assertEqual(len(overlap),1)
        half,_=convert_note_midi(annotation({0:[(0,.016,40.5)]}),2,.016)
        self.assertEqual(int(half[0,0]),1)
        self.assertEqual(identifiers('03_SS1-100-C#_comp')['performer_id'],'03')
        with self.assertRaises(AnnotationError):
            convert_note_midi(annotation({0:[(0,.032,40),(.016,.032,41)]}),5,.064)
        for bad in [annotation({0:[(0,.016,65)]}),annotation({0:[(-.01,.02,40)]}),annotation({0:[(0,1,40)]})]:
            with self.assertRaises(AnnotationError): convert_note_midi(bad,5,.064)
        missing=annotation();missing['annotations'].pop()
        with self.assertRaises(AnnotationError): convert_note_midi(missing,5,.064)

    def test_isolated_cpu_and_download_overlap_only_new_dev_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with workflow_lease(root,'download','guitarset'):
                with workflow_lease(root,'dev_lr_trial'):
                    with self.assertRaises(ValueError):
                        with workflow_lease(root,'dev_error_examples'): pass
                with self.assertRaises(ValueError):
                    with workflow_lease(root,'dev_train'): pass
            with workflow_lease(root,'guitarset_prepare','guitarset'):
                with workflow_lease(root,'dev_lr_trial'): pass
                with self.assertRaises(ValueError):
                    with workflow_lease(root,'prepare','guitarset'): pass
            with self.assertRaises(InterruptedError):
                with waiting_workflow_lease(root,'dev_lr_trial',Probe(True)): pass

    def test_stable_first_error_categories(self):
        y=torch.tensor([[25,0,2,25,25,25],[1,25,25,25,25,25]])
        p=torch.tensor([[3,25,4,25,25,25],[25,25,25,25,25,25]])
        self.assertEqual(first_errors(y,p),dict(false=(0,0),missed=(0,1),wrong=(0,2)))

    def test_timestamp_precision_no_grid_change_or_clipping(self):
        events=[]
        y,_=convert_note_midi(annotation({0:[(0,.032,40)]}),3,.0319999,
                             audio_sample_rate=44100,rounding_events=events)
        self.assertEqual(y[:,0].tolist(),[0,0,25])
        self.assertFalse(events[0]['times_modified'])
        self.assertAlmostEqual(events[0]['original_offset'],.032)
        with self.assertRaises(AnnotationError):
            convert_note_midi(annotation({0:[(0,.0320001,40)]}),3,.0319999,audio_sample_rate=44100)
        with self.assertRaises(AnnotationError):
            convert_note_midi(annotation({0:[(0,.0321,40)]}),3,.032,audio_sample_rate=44100)

    def test_preparation_resume_missing_jams_and_quarantine(self):
        fixture=fixtures.Acceptance();fixture.setUp()
        try:
            names=['00_BN3-154-E_comp','04_BN3-154-E_comp','01_BN3-154-E_comp']
            records=[fixture.record('temporary',name+'_mic') for name in names]
            jams={name:fixture.annotation(annotation({0:[(0,.032,40)]}),name+'.jams') for name in names[:2]}
            folder=fixture.root/'prepared'
            report=prepare_tracks([r.audio_path for r in records],jams,folder,Probe(),reserve_gib=0)
            self.assertFalse(report['splits_assigned'])
            self.assertEqual(len(report['records']),1)
            self.assertEqual(len(report['rejected']),2)
            with patch('guitarset_workflow.sf.SoundFile',side_effect=AssertionError('Must reuse decoded tracks')):
                resumed=prepare_tracks([r.audio_path for r in records],jams,folder,Probe(),reserve_gib=0)
            self.assertEqual(report['counts'],resumed['counts'])
            labels=Path(report['records'][0]['labels_path'])
            labels.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                prepare_tracks([r.audio_path for r in records],jams,folder,Probe(),reserve_gib=0)
        finally:
            fixture.tearDown()

    def test_four_models_lr_resume_and_initial_weights(self):
        fixture=fixtures.Acceptance();fixture.setUp()
        try:
            train,val=fixture.data()
            data=dict(train=FrameSelection(train,[i%len(train) for i in range(257)]),val=val)
            config=dict(root=str(fixture.root),device='cpu',learning_rate=.0003,reserve_gib=0,checkpoint_every_steps=1)
            from experiment_runner import MODEL_ORDER
            with patch('dev_lr_trial.project_event'):
                for name in MODEL_ORDER:
                    ref=fixture.root/name/'continuous';res=fixture.root/name/'resumed'
                    one=train_trial_model(config,data,[],ref,name,Probe(),{})
                    with self.assertRaises(InterruptedError):
                        train_trial_model(config,data,[],res,name,Probe(True),{})
                    stopped=torch.load(res/'last_checkpoint.pt',weights_only=True)
                    self.assertEqual(stopped['next_batch'],1)
                    two=train_trial_model(config,data,[],res,name,Probe(),{})
                    a=torch.load(ref/'last_checkpoint.pt',weights_only=True)
                    b=torch.load(res/'last_checkpoint.pt',weights_only=True)
                    self.assertEqual(a['history'],b['history'])
                    self.assertEqual(tensor_digest(a['model_state_dict']),tensor_digest(b['model_state_dict']))
                    from benchmark_workflow import digest
                    self.assertEqual(digest(a['optimizer_state_dict']),digest(b['optimizer_state_dict']))
                    before=sha(ref/'last_checkpoint.pt')
                    train_trial_model(config,data,[],ref,name,Probe(),{})
                    self.assertEqual(before,sha(ref/'last_checkpoint.pt'))
                    with self.assertRaises(ValueError):
                        train_trial_model(dict(config,learning_rate=.0005),data,[],ref,name,Probe(),{})
                    torch.manual_seed(42)
                    import models
                    self.assertEqual(one['initial_state_sha256'],tensor_digest(getattr(models,name)().state_dict()))
        finally:
            fixture.tearDown()


def sha(path):
    from packed_dataset import sha256
    return sha256(path)
