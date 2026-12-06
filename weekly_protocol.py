"""Explicit performer splits and a persistent, suspend-aware GPU wall-time budget."""
from __future__ import annotations
import bisect
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np
from torch.utils.data import Dataset
from audio_utils import atomic_json_save
from process_monitor import read_json_snapshot

POLICY='guitarset_performer_v1'
MODELS=('TabCNNBaseline','FullFrequencyUNet','TruncatedFrequencyUNet',
        'AdditiveFrequencyEncoder','FrequencyUNetPlusPlus','FrequencyLinkNet')

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=True).encode()).hexdigest()

def build_folds(records, duplicate_ids):
    if len(records)!=len(duplicate_ids):raise ValueError('Duplicate audit coverage differs')
    performers=sorted({r['performer_id'] for r in records})
    if performers!=[f'{i:02d}' for i in range(6)]:raise ValueError('Six GuitarSet performers required')
    folds=[]
    for number,test in enumerate(performers):
        val=performers[(number+1)%6]
        parts={s:[] for s in ('train','val','test')}
        for i,r in enumerate(records):
            part='test' if r['performer_id']==test else 'val' if r['performer_id']==val else 'train'
            parts[part].append(i)
        # Remove every member of a duplicate component crossing a boundary, not just one copy.
        locations={}
        for split,ids in parts.items():
            for i in ids:locations.setdefault(duplicate_ids[i],set()).add(split)
        excluded=[i for ids in parts.values() for i in ids if len(locations[duplicate_ids[i]])>1]
        parts={s:[i for i in ids if i not in excluded] for s,ids in parts.items()}
        if any(not ids for ids in parts.values()):raise ValueError('Duplicate exclusions emptied a split')
        folds.append(dict(fold=number,test_performer=test,val_performer=val,parts=parts,excluded=sorted(excluded),
                          composition_overlap=sorted(set(records[i]['composition_id'] for i in parts['train']) &
                                                     set(records[i]['composition_id'] for i in parts['test']))))
    return dict(policy=POLICY,performers=performers,duplicate_ids=duplicate_ids,folds=folds,
                composition_disjoint=False,record_ids=[r['audio_path'] for r in records])

class PerformerDataset(Dataset):
    """Track-preserving view; original composition group_ids are never rewritten."""
    def __init__(self, packed, records, protocol, fold, split, *, limit_frames=None):
        if protocol['policy']!=POLICY or split not in ('train','val','test'):raise ValueError('Invalid performer protocol')
        self.source=packed;self.records_metadata=records;self.protocol=protocol;self.fold=fold;self.split=split
        self.track_ids=tuple(protocol['folds'][fold]['parts'][split]);self.offsets=[0]
        for i in self.track_ids:self.offsets.append(self.offsets[-1]+records[i]['frames'])
        self.length=min(limit_frames,self.offsets[-1]) if limit_frames is not None else self.offsets[-1]
        self.selection=(tuple(map(int,np.random.default_rng(42 if split=='train' else 43).permutation(self.offsets[-1])[:self.length]))
                        if limit_frames is not None else None)
        if self.length<1:raise ValueError('Empty performer selection')
        self.performer_ids=frozenset(records[i]['performer_id'] for i in self.track_ids)
        self.record_ids=frozenset(records[i]['audio_path'] for i in self.track_ids)
        self.duplicate_ids=frozenset(protocol['duplicate_ids'][i] for i in self.track_ids)
        self.group_ids=frozenset(records[i]['group_id'] for i in self.track_ids)
        self.protocol_id=fingerprint(protocol)
        self.checkpoint_signature=fingerprint(dict(source=packed.checkpoint_signature,protocol=self.protocol_id,
                                                   fold=fold,split=split,tracks=self.track_ids,length=self.length,selection=self.selection))
    def __len__(self):return self.length
    def translate(self,index):
        if type(index) is not int or not 0<=index<len(self):raise IndexError(index)
        if self.selection is not None:index=self.selection[index]
        local=bisect.bisect_right(self.offsets,index)-1;track=self.track_ids[local]
        return self.source.source._offsets[track]+index-self.offsets[local]
    def __getitem__(self,index):return self.source[self.translate(index)]
    def __getitems__(self,indices):return self.source.__getitems__([self.translate(i) for i in indices])
    def assert_unchanged(self):
        if fingerprint(self.protocol)!=self.protocol_id:raise ValueError('Performer protocol changed')
        expected=PerformerDataset(self.source,self.records_metadata,self.protocol,self.fold,self.split,
                                  limit_frames=self.length if self.selection is not None else None)
        for field in ('checkpoint_signature','performer_ids','record_ids','duplicate_ids','group_ids'):
            if getattr(self,field)!=getattr(expected,field):raise ValueError('Performer view changed')
        self.source.assert_unchanged()

def validate_performer_pair(train,val):
    if not isinstance(train,PerformerDataset) or not isinstance(val,PerformerDataset):
        raise ValueError('Performer policy requires audited PerformerDataset views')
    if train.split!='train' or val.split!='val' or train.fold!=val.fold or train.protocol_id!=val.protocol_id:
        raise ValueError('Performer protocol/split mismatch')
    train.assert_unchanged();val.assert_unchanged()
    for key in ('performer_ids','record_ids','duplicate_ids'):
        if getattr(train,key)&getattr(val,key):raise ValueError('Performer/record/duplicate leakage: '+key)

def performer_summary(results):
    """Paired performer resamples, never frame-level pseudoreplication."""
    names=sorted(results)
    if not names or any(len(results[n])!=6 for n in names):raise ValueError('Six held performers required per model')
    draws=np.random.default_rng(42).integers(0,6,size=(1000,6))
    rows={}
    for name in names:
        values=np.asarray(results[name],dtype=float)
        if not np.isfinite(values).all():raise ValueError('Nonfinite performer metrics')
        estimates=values[draws].mean(1)
        rows[name]=dict(performer_f1=values.tolist(),macro_performer_f1=float(values.mean()),
                        ci95=np.percentile(estimates,[2.5,97.5]).tolist())
    differences={a+' minus '+b:np.percentile((np.asarray(results[a])-np.asarray(results[b]))[draws].mean(1),[2.5,97.5]).tolist()
                 for i,a in enumerate(names) for b in names[i+1:]}
    return dict(models=rows,paired_differences_ci95=differences,draws=draws.tolist(),seed=42,repeats=1000,
                unit='held_out_performer',limitations='Six performers, one training seed; repeated compositions')

class GPUBudget:
    def __init__(self,path,*,limit_seconds=30*3600,clock=time.monotonic):
        self.path=Path(path);self.clock=clock;self.limit=limit_seconds;self.lock=threading.RLock()
        old=read_json_snapshot(self.path) if self.path.exists() else dict(used_seconds=0,limit_seconds=limit_seconds)
        if old['limit_seconds']!=limit_seconds:raise ValueError('GPU budget limit changed')
        self.used=old['used_seconds'];self.active=False;self.last=clock();self.error=None
    def tick(self):
        with self.lock:
            now=self.clock();delta=max(0,now-self.last);self.last=now
            # The budget thread ticks twice/second. Large gaps are suspend/debug pauses.
            if self.active:self.used+=min(delta,2.)
            atomic_json_save(dict(used_seconds=self.used,limit_seconds=self.limit,active=self.active,
                                 counting='active worker wall time; long suspend gaps capped at 2s'),self.path)
    def expired(self):
        if self.error:raise self.error
        return self.used>=self.limit
    @contextmanager
    def measure(self):
        if self.expired():raise InterruptedError('30h GPU budget exhausted')
        self.active=True;self.last=self.clock();quit=threading.Event()
        def beat():
            try:
                while not quit.wait(.5):self.tick()
            except Exception as exc:self.error=exc
        thread=threading.Thread(target=beat,daemon=True);thread.start()
        try:yield
        finally:
            quit.set();thread.join();self.tick();self.active=False;self.tick()
