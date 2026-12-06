import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import test_infrastructure as fixtures
from dev_pilot import FrameSelection
from dev_regularization_trial import train_regularized_model, wait_reference
from tests.test_next_stage import Probe
from process_monitor import read_json_snapshot
from audio_utils import atomic_json_save
from packed_dataset import sha256
from profile_workflow import tensor_digest
from workflow_lock import workflow_lease


class RegularizationTests(unittest.TestCase):
    def test_reference_must_complete_successfully_and_no_gpu_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/'monitors'/'dev_lr_trial'/'all';directory.mkdir(parents=True)
            status=directory/'status.json';report=root/'report.json'
            config=dict(root=str(root),prerequisite_experiment='reference',reserve_gib=0)
            atomic_json_save(dict(complete=True,experiment_id='reference'),report)
            atomic_json_save(dict(state='error',pid=os.getpid()),status)
            with self.assertRaisesRegex(RuntimeError,'failed'):
                wait_reference(config,Probe(),report)
            atomic_json_save(dict(state='running',pid=os.getpid()),status)
            with patch('dev_regularization_trial.time.sleep',side_effect=lambda _:atomic_json_save(dict(state='completed',pid=os.getpid()),status)):
                wait_reference(config,Probe(),report)
            with self.assertRaises(InterruptedError):
                wait_reference(config,Probe(True),report)
            with workflow_lease(root,'dev_lr_trial'):
                with self.assertRaisesRegex(ValueError,'Conflicting workflow'):
                    with workflow_lease(root,'dev_regularization_trial'):
                        self.fail('Must not acquire concurrent GPU lease')

    def test_four_models_cpu_resume_fresh_weights_and_decay(self):
        fixture=fixtures.Acceptance();fixture.setUp()
        try:
            train,val=fixture.data();data=dict(train=FrameSelection(train,[i%len(train) for i in range(257)]),val=val)
            config=dict(root=str(fixture.root),device='cpu',learning_rate=.0003,weight_decay=.0001,reserve_gib=0,checkpoint_every_steps=1)
            from experiment_runner import MODEL_ORDER
            from benchmark_workflow import digest
            import models
            with patch('dev_regularization_trial.project_event'),patch('torch.cuda.is_available',return_value=False):
                for name in MODEL_ORDER:
                    ref=fixture.root/name/'continuous';res=fixture.root/name/'resumed'
                    torch.manual_seed(42);expected=tensor_digest(getattr(models,name)().state_dict())
                    first=train_regularized_model(config,data,[],ref,name,Probe(),{},expected_initial=expected)
                    self.assertEqual(first['initial_state_sha256'],expected)
                    with self.assertRaises(InterruptedError):
                        train_regularized_model(config,data,[],res,name,Probe(True),{},expected_initial=expected)
                    stopped=torch.load(res/'last_checkpoint.pt',weights_only=True)
                    self.assertEqual(stopped['next_batch'],1)
                    second=train_regularized_model(config,data,[],res,name,Probe(),{},expected_initial=expected)
                    a=torch.load(ref/'last_checkpoint.pt',weights_only=True);b=torch.load(res/'last_checkpoint.pt',weights_only=True)
                    self.assertEqual(a['history'],b['history'])
                    self.assertEqual(tensor_digest(a['model_state_dict']),tensor_digest(b['model_state_dict']))
                    self.assertEqual(digest(a['optimizer_state_dict']),digest(b['optimizer_state_dict']))
                    self.assertEqual(a['optimizer_state_dict']['param_groups'][0]['weight_decay'],.0001)
                    before=sha256(ref/'last_checkpoint.pt')
                    train_regularized_model(config,data,[],ref,name,Probe(),{},expected_initial=expected)
                    self.assertEqual(before,sha256(ref/'last_checkpoint.pt'))
                    with self.assertRaises(ValueError):
                        train_regularized_model(dict(config,weight_decay=.0002),data,[],ref,name,Probe(),{})
                    with self.assertRaisesRegex(ValueError,'Initial weights differ'):
                        train_regularized_model(config,data,[],fixture.root/'bad',name,Probe(),{},expected_initial='wrong')
        finally:
            fixture.tearDown()


if __name__=='__main__':
    unittest.main()
