import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn

from audio_utils import atomic_json_save
from process_monitor import Monitor, read_json_snapshot
from research_prepare import architecture_spec, conv_count, digest, pinned_inputs, protocol_summary, reusable, wait_children, write_markdown


class ResearchTests(unittest.TestCase):
    def test_parameter_counts_and_nested_topology(self):
        spec=architecture_spec();u=spec['unetpp'];l=spec['linknet']
        def block(a,b,k=3,bias=True):
            return nn.Sequential(nn.Conv1d(a,b,k,bias=bias),nn.BatchNorm1d(b))
        def count(model):
            return sum(p.numel() for p in model.parameters())
        for a,b in ((1,32),(32,64),(256,128)):
            self.assertEqual(conv_count(a,b),count(block(a,b)))
            self.assertEqual(conv_count(a,b,bias=False),count(block(a,b,bias=False)))
        channels=[32,64,128,256];parts=[]
        for i,b in enumerate(channels):
            parts += [block(1 if i==0 else channels[i-1],b),block(b,b)]
        for j in range(1,4):
            for i in range(4-j):
                b=channels[i]
                parts += [nn.ConvTranspose1d(channels[i+1],b,2,stride=2),block((j+1)*b,b),block(b,b)]
        heads=nn.ModuleList([nn.Linear(8192,26) for _ in range(6)])
        self.assertEqual(u['parameters'],count(nn.ModuleList(parts))+count(heads))
        self.assertEqual(len(u['nodes']),10)
        self.assertEqual(next(n for n in u['nodes'] if n['name']=='X0_3')['inputs'],['X0_0','X0_1','X0_2','up(X1_2)'])
        parts=[block(1,32,bias=False)]
        for a,b in ((32,64),(64,128),(128,256)):
            parts += [block(a,b,bias=False),block(a,b,1,bias=False)]+[block(b,b,bias=False) for _ in range(3)]
        for a,b in ((256,128),(128,64),(64,32)):
            m=a//4
            parts += [block(a,m,1,False),nn.Sequential(nn.ConvTranspose1d(m,m,3,stride=2,padding=1,output_padding=1,bias=False),nn.BatchNorm1d(m)),block(m,b,1,False)]
        self.assertEqual(l['parameters'],count(nn.ModuleList(parts))+count(heads))
        self.assertEqual([n['frequency'] for n in l['nodes']],[256,128,64,32,64,128,256])
        self.assertFalse(spec['implemented'])

    def test_identifiers_and_no_split_assignment(self):
        rows=[dict(annotation_path=f'{i:02d}_BN1-129-Eb_comp.jams',performer_id=f'{i:02d}',composition_id='BN1-129-Eb',
                   performance_style='comp',duration_seconds=1,timestamp_precision_events=[]) for i in range(6)]
        result=protocol_summary(dict(records=rows,rejected=[],total_frames=12))
        self.assertEqual(result['compositions_shared_across_performers'],1)
        self.assertFalse(result['splits_assigned']);self.assertFalse(result['trained']);self.assertFalse(result['evaluated'])
        rows[0]['composition_id']='wrong'
        with self.assertRaisesRegex(ValueError,'mismatch'):
            protocol_summary(dict(records=rows,rejected=[],total_frames=12))

    def test_receipt_and_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write_markdown(root,'Проверка',['Русский текст'])
            self.assertIn('Русский текст',(root/'REPORT.md').read_text(encoding='utf-8'))
            identity={'seed':42};section={'title':'test'}
            atomic_json_save(dict(identity=identity,outputs={str(root/'REPORT.md'):digest(root/'REPORT.md')},section=section),root/'complete.json')
            self.assertEqual(reusable(root,identity),section)
            with self.assertRaisesRegex(ValueError,'changed'):
                reusable(root,{'seed':43})
            (root/'REPORT.md').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'outputs changed'):
                reusable(root,identity)

    def test_parallel_children_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);children=[]
            with Monitor(root/'parent','research_prepare') as parent:
                for i in range(3):
                    d=root/str(i);d.mkdir()
                    p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(.5)'])
                    children.append((p,d,None,None))
                start=time.monotonic();wait_children(children,parent)
                self.assertLess(time.monotonic()-start,3)
            with Monitor(root/'failure','research_prepare') as parent:
                p=subprocess.Popen([sys.executable,'-c','raise RuntimeError("expected")'],stderr=subprocess.DEVNULL)
                with self.assertRaises(RuntimeError):
                    wait_children([(p,root,None,None)],parent)

    def test_stop_and_heartbeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with Monitor(root/'parent','research_prepare') as parent:
                first=read_json_snapshot(parent.directory/'status.json')['heartbeat']
                time.sleep(1.1)
                self.assertGreater(read_json_snapshot(parent.directory/'status.json')['heartbeat'],first)
                (parent.directory/'stop.request').touch()
                d=root/'child';d.mkdir()
                p=subprocess.Popen([sys.executable,'-c',
                    'import sys,time; from pathlib import Path; p=Path(sys.argv[1]);\nwhile not p.exists(): time.sleep(.05)',str(d/'stop.request')])
                with self.assertRaises(InterruptedError):
                    wait_children([(p,d,None,None)],parent)
                self.assertIsNotNone(p.poll())

    def test_source_changes_invalidate_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);repo=root/'repo';repo.mkdir()
            for name in ('dev_lr_trial.py','next_stage_report.py','workflow_lock.py','research_sources.json'):
                (repo/name).write_text('{}')
            base=root/'dev'/'experiments'/'dev_fp32_seed42_20261012';base.mkdir(parents=True)
            atomic_json_save({'code':{}},base/'experiment.json')
            for model in ('TabCNNBaseline','FullFrequencyUNet','TruncatedFrequencyUNet','AdditiveFrequencyEncoder'):
                (base/model).mkdir()
                for kind in ('best','last'):
                    (base/model/f'{kind}_checkpoint.pt').write_bytes(b'checkpoint')
            p=root/'guitarset'/'prepared_precision_v2';p.mkdir(parents=True)
            for name in ('audio','annotation','features','labels'):
                (p/name).write_bytes(b'fixture')
            row=dict(audio_path=str(p/'audio'),annotation_path=str(p/'annotation'),accepted=True,
                     features={'path':str(p/'features')},labels={'path':str(p/'labels')})
            atomic_json_save({'records':[row],'rejected':[]},p/'manifest.json')
            e=root/'dev'/'error_examples'/'audio_valya_20261014';e.mkdir(parents=True)
            (e/'examples.json').write_text('{}')
            source=root/'manifest.json';source.write_text('{}')
            config={'root':str(root),'chunks':[{'manifest':str(source)}]}
            with patch('research_prepare.REPO',repo):
                first=pinned_inputs(config)
                (p/'audio').write_bytes(b'changed')
                self.assertNotEqual(first,pinned_inputs(config))


if __name__=='__main__':
    unittest.main()
