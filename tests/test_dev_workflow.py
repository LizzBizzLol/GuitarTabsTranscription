import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import json
import io
import zipfile
import numpy as np
import soundfile as sf
import test_infrastructure as fixtures

from dev_workflow import annotation_index,match_annotation,verify_dev,aliases_and_overlap
from audio_utils import file_identity
from dataset import split_for_group
from process_monitor import Monitor
from training_artifacts import EpochArtifacts
from models import TabCNNBaseline


class DevTests(unittest.TestCase):
    def test_cross_full_split_conflict_stops_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            jam=root/'notes.jams'
            jam.write_text(json.dumps(fixtures.jam({6:[(0,80,0)]})))
            records=[]
            for split in ('train','val'):
                group=next(f'full-{i}' for i in range(1000) if split_for_group(f'full-{i}')==split)
                labels=root/f'{split}.pt'
                torch.save(dict(annotation=file_identity(jam)),labels)
                records.append(dict(group_id=group,split=split,labels_path=str(labels)))
            manifest=root/'manifest.json'
            manifest.write_text(json.dumps(dict(records=records)))
            report=dict(tracks=[dict(group_id='dev',jams=file_identity(jam))])
            with Monitor(root/'monitor','dev_audit') as monitor:
                with self.assertRaisesRegex(ValueError,'cross existing Full splits'):
                    aliases_and_overlap(report,dict(chunks=[dict(id='fixture',manifest=str(manifest))]),monitor)
                result=json.loads((monitor.directory/'overlap.json').read_text())
                self.assertEqual(len(result['cross_split_conflicts']),1)

    def test_integrity_and_explicit_missing_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            audio=io.BytesIO()
            sf.write(audio,np.zeros(256,dtype='float32'),16000,format='FLAC')
            archive=root/'dev.zip'
            with zipfile.ZipFile(archive,'w') as zipped:
                zipped.writestr('electric/Song__1/audio.flac',audio.getvalue())
                zipped.writestr('electric/Missing__1/audio.flac',audio.getvalue())
                zipped.writestr('jams/Song__1/part.jams',json.dumps(fixtures.jam()))
            source=root/'source'
            with zipfile.ZipFile(archive) as zipped:
                zipped.extractall(source)
            with Monitor(root/'monitor','verify') as monitor:
                with self.assertRaisesRegex(ValueError,'lack JAMS'):
                    verify_dev(archive,source,monitor)
                pending=json.loads((monitor.directory/'verification.json').read_text())
                self.assertFalse(pending['complete'])
                self.assertEqual(pending['decoded_flac'],2)
                accepted=verify_dev(archive,source,monitor,allow_missing=True)
                self.assertTrue(accepted['complete'])
                self.assertEqual(len(accepted['tracks']),1)
                self.assertEqual(len(accepted['rejected']),1)
                (source/'electric'/'Song__1'/'audio.flac').write_bytes(b'broken')
                with self.assertRaisesRegex(ValueError,'CRC mismatch'):
                    verify_dev(archive,source,monitor,allow_missing=True)

    def test_exact_annotation_matching(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            jams=root/'jams'/'Song__1 - Guitar__midi'/'part.jams'
            jams.parent.mkdir(parents=True)
            jams.touch()
            audio=root/'electric'/'Song__1 - Guitar__midi'/'Song__1 - Guitar__midi'/'audio.flac'
            self.assertEqual(match_annotation(audio,root,annotation_index(root)),(jams,'Song'))
            with self.assertRaisesRegex(ValueError,'Missing JAMS'):
                match_annotation(root/'unknown'/'a.flac',root,annotation_index(root))
            duplicate=root/'other'/'Song__1 - Guitar__midi'/'part.jams'
            duplicate.parent.mkdir(parents=True)
            duplicate.touch()
            with self.assertRaisesRegex(ValueError,'Ambiguous'):
                match_annotation(audio,root,annotation_index(root))

    def test_artifact_export_preserves_state(self):
        with tempfile.TemporaryDirectory() as directory:
            model=TabCNNBaseline().train()
            before={k:v.clone() for k,v in model.state_dict().items()}
            rng=torch.get_rng_state().clone()
            artifacts=EpochArtifacts(Path(directory)/'baseline',model,'Test',
                samples=[(torch.zeros(1,256),dict(split='val',frame=0))],cohort='same')
            artifacts(dict(epoch=0,train_loss=2,validation=dict(loss=3,active_f1=.2)))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertTrue(model.training)
            for k,v in model.state_dict().items():
                self.assertTrue(torch.equal(v,before[k]))
            self.assertTrue((Path(directory)/'model_comparison.png').exists())

