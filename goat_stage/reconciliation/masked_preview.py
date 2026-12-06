"""Render examples and coverage without opening any model Test scores."""
from pathlib import Path
import sys
from audio_utils import atomic_json_save
from experiment_runner import stage_logs
from process_monitor import Monitor
from workflow_lock import waiting_workflow_lease
from goat_stage.common import CONFIG,digest,read,resource_check


def run(config,monitor):
    import numpy as np
    import soundfile as sf
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    folder=Path(config['data_root'])/'goat'/config['experiment_id']/'masked_v5'
    report=read(folder/'report.json')
    examples=[next(r for r in report['items'] if r['split']==s) for s in ('train','val')]
    examples += [r for r in report['items'] if r['split']=='test']
    output=folder/'preview'; output.mkdir(exist_ok=True)
    artifacts=[]
    for i,r in enumerate(examples):
        labels=np.load(r['labels'],mmap_mode='r'); mask=np.load(r['mask'],mmap_mode='r')
        active=np.where(((labels<25)&mask).any(axis=1))[0]
        left=max(0,int(active[0])-31); right=min(len(labels),left+500)
        audio=next(a for a in r['audio'] if a['version']=='di')
        with sf.SoundFile(audio['path']) as stream:
            sr=stream.samplerate; stream.seek(round(left*.016*sr))
            wave=stream.read(round((right-left)*.016*sr),dtype='float32',always_2d=True).mean(axis=1)
        fig,axes=plt.subplots(3,1,figsize=(12,7),sharex=True,gridspec_kw={'height_ratios':[1,1,2]})
        stride=max(1,len(wave)//16000)
        axes[0].plot(left*.016+np.arange(0,len(wave),stride)/sr,wave[::stride],linewidth=.5,color='#306e85')
        coverage=r['evidence']['coverage']['verified_fraction']
        axes[0].set_title(f"{r['item']} | {r['split']} | verified string-frames {coverage:.3%} | no model predictions",fontsize=12)
        axes[0].set_ylabel('DI amplitude',fontsize=11)
        extent=[left*.016,right*.016,6.5,.5]
        axes[1].imshow(mask[left:right].T,aspect='auto',interpolation='nearest',extent=extent,
                       cmap=ListedColormap(['#cf8157','#79a38d']),vmin=0,vmax=1)
        axes[1].set_ylabel('Verified mask',fontsize=11)
        axes[1].set_yticks(range(1,7))
        for s in range(6):
            axis=axes[2]
            y=labels[left:right,s]; valid=mask[left:right,s]
            edges=np.r_[0,np.flatnonzero((y[1:]!=y[:-1])|(valid[1:]!=valid[:-1]))+1,len(y)]
            for a,b in zip(edges,edges[1:]):
                if not valid[a]:
                    axis.broken_barh([((left+a)*.016,(b-a)*.016)],(s+1-.3,.6),facecolors='#cf8157')
                elif y[a]<25:
                    axis.broken_barh([((left+a)*.016,(b-a)*.016)],(s+1-.3,.6),facecolors='#79a38d')
                    if (b-a)*.016>.12:
                        axis.text((left+(a+b)/2)*.016,s+1,str(y[a]),ha='center',va='center',fontsize=11)
        axes[2].set_ylim(6.5,.5); axes[2].set_yticks(range(1,7))
        axes[2].set_ylabel('GP string / fret',fontsize=11)
        axes[2].set_xlabel('Aligned seconds; orange = unknown (excluded), green mask = verified',fontsize=11)
        for ax in axes: ax.tick_params(labelsize=11)
        fig.tight_layout(); path=output/(r['item']+'.png'); fig.savefig(path,dpi=150); plt.close(fig)
        artifacts.append(dict(item=r['item'],png=str(path),sha256=digest(path),start_frame=left,end_frame=right))
        resource_check(monitor,folder,config)
        monitor.update(phase='Masked target preview',completed=i+1,total=len(examples),unit='items')
    atomic_json_save(dict(complete=True,visually_reviewed=False,examples=artifacts),output/'index.json')


def main():
    config=read(CONFIG)
    directory=Path(config['data_root'])/'monitors/goat_mamba/masked_preview'
    with Monitor(directory,'goat_mask_preview') as monitor,stage_logs(directory):
        with waiting_workflow_lease(config['data_root'],'goat_mask_preview',monitor): run(config,monitor)


if __name__=='__main__': main()
