"""Seal reviewed masked data; this does not grant GPU queue admission."""
import argparse
from pathlib import Path
import numpy as np
from audio_utils import atomic_json_save
from experiment_runner import stage_logs
from process_monitor import Monitor
from goat_stage.common import CONFIG,digest,pin,read,resource_check


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--confirm-reviewed',action='store_true')
    args=parser.parse_args()
    if not args.confirm_reviewed: raise ValueError('Review every preview PNG before confirming')
    config=read(CONFIG); folder=Path(config['data_root'])/'goat'/config['experiment_id']
    with Monitor(Path(config['data_root'])/'monitors/goat_mamba/seal_data','goat_masked_data_seal') as monitor,stage_logs(Path(config['data_root'])/'monitors/goat_mamba/seal_data'):
        index_path=folder/'masked_v5/preview/index.json'; index=read(index_path)
        for example in index['examples']:
            if digest(example['png'])!=example['sha256']: raise ValueError('Preview changed')
        manifest_path=folder/'mel_cache_v1/manifest.json'; manifest=read(manifest_path)
        checked=[]
        groups={s:set() for s in ('train','val','test')}
        for i,r in enumerate(manifest['records']):
            resource_check(monitor,folder,config)
            values={k:np.load(r[k],mmap_mode='r',allow_pickle=False) for k in ('features','labels','mask')}
            try:
                x,y,m=values['features'],values['labels'],values['mask']
                if x.shape!=(r['frames'],256) or y.shape!=(r['frames'],6) or m.shape!=y.shape: raise ValueError('Shape mismatch')
                if x.dtype!=np.float32 or y.dtype!=np.uint8 or m.dtype!=np.bool_: raise ValueError('Cache dtype mismatch')
                if not np.array_equal(y==255,~m): raise ValueError('Unknown targets must exactly match mask')
                if ((y[m]>25)|(y[m]<0)).any(): raise ValueError('Invalid known fret')
                for start in range(0,len(x),8192):
                    if not np.isfinite(x[start:start+8192]).all(): raise ValueError('Nonfinite Mel cache')
                for k in values:
                    if digest(r[k])!=r[k+'_sha256']: raise ValueError('Cache hash mismatch')
                checked.append(dict(item=r['item'],version=r['version'],split=r['split'],group=r['group'],
                                    frames=r['frames'],verified=int(m.sum())))
                groups[r['split']].add(r['group'])
            finally:
                for value in values.values(): value._mmap.close()
            monitor.update(phase='Seal masked cache and leakage checks',completed=i+1,total=len(manifest['records']),unit='recordings')
        if groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test']:
            raise ValueError('Component leakage detected')
        index['visually_reviewed']=True
        atomic_json_save(index,index_path)
        result=dict(data_admitted=True,gpu_queue_admitted=False,training_started=False,
                    protocol='masked_v5',authorization='Lisa approved masks with coverage reporting on 2026-10-21',
                    manifest=str(manifest_path),manifest_sha256=digest(manifest_path),
                    masked_report_sha256=digest(folder/'masked_v5/report.json'),
                    visual_checks_sha256=digest(index_path),cache_records=len(checked),
                    frames=sum(r['frames'] for r in checked),checked=checked,
                    limitation='Masked comparison only: retained Test3/7 player1, 30.121% of retained string-frame targets verified; no unseen-player claim',
                    next_gate='Official Mamba CUDA repeatability, real-resource pilots and used+1.3forecast<=66h')
        pin(folder/'data_admission_masked_v5.json',result)


if __name__=='__main__': main()
