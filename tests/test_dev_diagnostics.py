import json
import random
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset

from dev_diagnostics import confusion_metrics, occlusion, read_only_eval, evaluate_strings, run_cached_task
from process_monitor import Monitor, read_json_snapshot
from train_utils import GuitarTabLoss
from models import TabCNNBaseline


class Probe:
    def __init__(self, stop=False):
        self.stop = stop
    def stopping(self):
        return self.stop
    def update(self, **kwargs):
        pass


class BandModel(torch.nn.Module):
    def forward(self, x):
        value = x[:, 0, :8].sum(1)
        out = torch.zeros(len(x), 6, 26)
        out[:, :, 0] = value[:, None]
        out[:, :, 1] = -value[:, None]
        return out


class DiagnosticsTests(unittest.TestCase):
    def test_counts_wrong_frets_and_silence(self):
        c = torch.zeros(6,26,26,dtype=torch.long)
        c[:,3,3]=2
        c[:,3,4]=1
        c[:,3,25]=1
        c[:,25,3]=1
        c[:,25,25]=8
        result=confusion_metrics(c)
        s=result['strings'][0]
        self.assertEqual(s['string'],6)
        self.assertEqual((s['tp'],s['fp'],s['fn']),(2,2,2))
        self.assertEqual(s['active_f1'],.5)
        self.assertEqual(s['non_silent_accuracy'],.5)
        self.assertEqual(result['aggregate']['tp'],12)
        self.assertEqual(result['aggregate']['active_f1'],.5)
        silent=torch.zeros_like(c);silent[:,25,25]=10
        self.assertEqual(confusion_metrics(silent)['aggregate']['active_f1'],0)
        predicted_silence=torch.zeros_like(c);predicted_silence[:,3,25]=10
        self.assertEqual(confusion_metrics(predicted_silence)['aggregate']['recall'],0)
        perfect=torch.zeros_like(c);perfect[:,0,0]=10
        self.assertEqual(confusion_metrics(perfect)['aggregate']['active_f1'],1)
        with self.assertRaises(ValueError):
            confusion_metrics(-c)

    def test_occlusion_fixed_class_exact_signed_influence(self):
        model=BandModel()
        x=torch.ones(1,1,256)
        before=x.clone()
        result=occlusion(model,x)
        self.assertEqual(result['classes'],[0]*6)
        # Original logit 8, masked logit -40. Do not switch to class 1.
        self.assertEqual(result['delta_logit'][0][0],48)
        self.assertEqual(result['delta_logit'][0][1:],[0]*31)
        self.assertEqual(result['bands'][31],[248,256])
        self.assertTrue(torch.equal(x,before))
        with self.assertRaises(ValueError):
            occlusion(model,torch.ones(2,1,256))

    def test_modes_rng_bn_preserved_including_failure(self):
        model=TabCNNBaseline()
        model.train();model.encoder[0][1].eval()
        modes=[m.training for m in model.modules()]
        state={k:v.clone() for k,v in model.state_dict().items()}
        cpu=torch.get_rng_state().clone();py=random.getstate();np_state=np.random.get_state()
        with self.assertRaises(RuntimeError):
            with read_only_eval(model):
                self.assertFalse(any(m.training for m in model.modules()))
                model(torch.ones(1,1,256))
                torch.rand(4);random.random();np.random.rand()
                raise RuntimeError('fixture')
        self.assertTrue(torch.equal(cpu,torch.get_rng_state()))
        self.assertEqual(py,random.getstate())
        self.assertTrue(np.array_equal(np_state[1],np.random.get_state()[1]))
        self.assertEqual(modes,[m.training for m in model.modules()])
        self.assertTrue(all(torch.equal(state[k],v) for k,v in model.state_dict().items()))

    def test_complete_task_reuse_tamper_and_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);calls=[]
            def work():
                calls.append(1);return {'done':True}
            self.assertEqual(run_cached_task(folder,'a',Probe(),work),{'done':True})
            run_cached_task(folder,'a',Probe(),work)
            self.assertEqual(calls,[1])
            (folder/'a.json').write_text('{}')
            with self.assertRaises(ValueError):
                run_cached_task(folder,'a',Probe(),work)
            with self.assertRaises(InterruptedError):
                run_cached_task(folder,'b',Probe(True),work)
            self.assertFalse((folder/'b.receipt.json').exists())

    def test_evaluation_whole_counts_and_saved_metric_guard(self):
        model=BandModel()
        f=torch.ones(257,1,256);y=torch.zeros(257,6,dtype=torch.long)
        dataset=TensorDataset(f,y)
        loss=float(GuitarTabLoss()(model(f),y))
        expected=dict(active_f1=1.,non_silent_accuracy=1.,loss=loss)
        result=evaluate_strings(model,dataset,'cpu',Probe(),expected)
        self.assertEqual(result['examples'],257)
        self.assertEqual(result['aggregate']['tp'],257*6)
        with self.assertRaises(ValueError):
            evaluate_strings(model,dataset,'cpu',Probe(),dict(expected,active_f1=.5))

    def test_monitor_error_and_second_heartbeat(self):
        import time
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'monitor'
            with self.assertRaises(ValueError):
                with Monitor(path,'diagnostic_fixture') as monitor:
                    first=read_json_snapshot(path/'status.json')['heartbeat']
                    time.sleep(1.15)
                    self.assertGreater(read_json_snapshot(path/'status.json')['heartbeat'],first)
                    raise ValueError('fixture error')
            self.assertEqual(read_json_snapshot(path/'status.json')['state'],'error')


if __name__=='__main__':
    unittest.main()
