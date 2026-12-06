"""Observed CPU Log-Mel cache, retaining unknown string-frame masks."""
import os
from pathlib import Path
import numpy as np
import torch

from audio_utils import atomic_json_save,compute_log_mel,file_identity
from experiment_runner import stage_logs
from process_monitor import Monitor
from workflow_lock import waiting_workflow_lease
from goat_stage.common import CONFIG,digest,pin,read,resource_check


def save_array(path,value):
    path=Path(path); path.parent.mkdir(exist_ok=True,parents=True)
    partial=path.with_name(path.name+'.partial')
    with partial.open('wb') as stream:
        np.save(stream,value,allow_pickle=False); stream.flush(); os.fsync(stream.fileno())
    os.replace(partial,path)


def run(config,monitor):
    import soundfile as sf
    torch.set_num_threads(2)
    folder=Path(config['data_root'])/'goat'/config['experiment_id']
    source=folder/'masked_v5'
    report=read(source/'report.json')
    out=folder/'mel_cache_v1'; out.mkdir(exist_ok=True)
    pin(out/'registration.json',dict(masked_report_sha256=digest(source/'report.json'),
        code_sha256=digest(__file__),audio_utils_sha256=digest(Path(__file__).resolve().parents[2]/'audio_utils.py'),
        input=dict(sample_rate=16000,n_fft=2048,hop_length=256,n_mels=256,center=True,power=1.,log='log10(amplitude+1e-5)'),
        labels_order=[1,2,3,4,5,6],unknown=255,silence=25,device='cpu'))
    records=[]; total=sum(len(r['audio']) for r in report['items'])
    for item in report['items']:
        for audio in item['audio']:
            resource_check(monitor,folder,config)
            destination=out/item['item']/audio['version']; destination.mkdir(parents=True,exist_ok=True)
            receipt=destination/'record.json'; identity=file_identity(audio['path'])
            if receipt.exists():
                r=read(receipt)
                if r['source_identity']!=identity: raise ValueError('Mel source changed')
                for key in ('features','labels','mask'):
                    if digest(r[key])!=r[key+'_sha256']: raise ValueError('Mel cache changed')
            else:
                wave,sr=sf.read(audio['path'],dtype='float32',always_2d=True)
                mel=compute_log_mel(torch.from_numpy(wave.T.copy()),sr,source=audio['path']).numpy()
                labels=np.load(item['labels'],allow_pickle=False)
                mask=np.load(item['mask'],allow_pickle=False)
                extra=len(mel)-len(labels)
                if extra==1:
                    labels=np.concatenate((labels,np.full((1,6),255,dtype=np.uint8)))
                    mask=np.concatenate((mask,np.zeros((1,6),dtype=bool)))
                elif extra: raise ValueError('Unexpected Log-Mel frame count mismatch')
                r=dict(item=item['item'],version=audio['version'],split=item['split'],group=item['group'],
                       player=item['player'],source_identity=identity,frames=len(mel),resampling_tail_frames_masked=extra)
                for key,value in (('features',mel),('labels',labels),('mask',mask)):
                    p=destination/(key+'.npy'); save_array(p,value)
                    r[key]=str(p); r[key+'_sha256']=digest(p)
                atomic_json_save(r,receipt)
            records.append(r)
            monitor.update(phase='CPU Log-Mel cache',completed=len(records),total=total,unit='recordings',
                           current_file=audio['path'])
    atomic_json_save(dict(complete=True,training_admitted=False,records=records,
                         masked_report_sha256=digest(source/'report.json'),gpu_seconds=0),out/'manifest.json')


def main():
    config=read(CONFIG); directory=Path(config['data_root'])/'monitors/goat_mamba/mel_cache'
    with Monitor(directory,'goat_mel_cache') as monitor,stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_mel_cache',monitor): run(config,monitor)


if __name__=='__main__': main()
