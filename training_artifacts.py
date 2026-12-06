"""Read-only epoch curves and fixed validation activations for laboratory reports."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from audio_utils import atomic_json_save
from visualizer import extract_feature_maps, plot_feature_maps


def fixed_validation_samples(dataset, path):
    import json
    from dataset import cached_features
    records={str(Path(r.audio_path).resolve()):r for r in dataset.records}
    samples=[]
    for item in json.loads(Path(path).read_text(encoding='utf-8')):
        record=records.get(str(Path(item['audio_path']).resolve()))
        if item.get('split')!='val' or record is None or record.group_id!=item['group_id']:
            raise ValueError('Fixed example is not in the current Val dataset')
        payload=dataset._read_labels(record)
        frame=item['frame']
        if type(frame) is not int or not 0<=frame<len(payload['labels']) or not (payload['labels'][frame]!=25).any():
            raise ValueError('Expected a sounding valid Val frame')
        features=cached_features(record.audio_path,dataset.cache_dir,dataset.config)
        samples.append((features[frame:frame+1].clone(),item))
    return samples


def plot_history(history, title):
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    epochs = [item['epoch']+1 for item in history]
    axes[0].plot(epochs,[item['train_loss'] for item in history], 'o-',label='Train')
    axes[0].plot(epochs,[item['validation']['loss'] for item in history], 'o-',label='Val')
    axes[1].plot(epochs,[item['validation']['active_f1'] for item in history], 'o-')
    axes[0].set(xlabel='Epoch',ylabel='Weighted loss')
    axes[1].set(xlabel='Epoch',ylabel='Val active F1',ylim=(0,1))
    axes[0].legend()
    fig.suptitle(title)
    return fig


class EpochArtifacts:
    """Callable on_epoch adapter; never edits model, optimizer, RNG or checkpoint."""
    def __init__(self, directory, model, title, *, samples=(), history=(), cohort=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.model,self.title = model,title
        self.samples = tuple(samples)
        self.history = list(history)
        self.cohort = cohort

    def activations(self, epoch):
        device = next(self.model.parameters()).device
        for i,(frame,metadata) in enumerate(self.samples):
            if metadata.get('split') != 'val':
                raise ValueError('Feature-map examples must belong to Val')
            maps = extract_feature_maps(self.model,frame.unsqueeze(0).to(device))
            fig,_ = plot_feature_maps(maps)
            fig.suptitle(f'{self.title} | epoch {epoch} | Val example {i+1}\nActivations, not proven tonic/overtone detectors')
            fig.savefig(self.directory/f'features_epoch_{epoch:03d}_sample_{i:02d}.png',dpi=150)
            plt.close(fig)
            atomic_json_save(dict(metadata,epoch=epoch,title=self.title),self.directory/f'example_{i:02d}.json')

    def __call__(self, item):
        self.history = [old for old in self.history if old['epoch']!=item['epoch']] + [item]
        self.history.sort(key=lambda value:value['epoch'])
        atomic_json_save(dict(title=self.title,cohort=self.cohort,history=self.history),self.directory/'curves.json')
        fig=plot_history(self.history,self.title)
        fig.savefig(self.directory/'learning_curves.png',dpi=150)
        plt.close(fig)
        self.activations(item['epoch']+1)
        if self.cohort:
            compare_histories(self.directory.parent,self.cohort)


def compare_histories(root, cohort, *, pattern='*/curves.json'):
    import json
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    found=False
    for path in sorted(Path(root).glob(pattern)):
        payload=json.loads(path.read_text(encoding='utf-8'))
        if payload.get('cohort')!=cohort:
            continue
        found=True
        rows=payload['history']
        x=[r['epoch']+1 for r in rows]
        for ax,values in zip(axes,([r['train_loss'] for r in rows],
                                  [r['validation']['loss'] for r in rows],
                                  [r['validation']['active_f1'] for r in rows])):
            ax.plot(x,values,'o-',label=payload['title'])
    if found:
        for ax,title in zip(axes,('Train loss','Val loss','Val active F1')):
            ax.set(title=title,xlabel='Epoch')
        axes[2].set_ylim(0,1)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncol=2,fontsize=8)
        fig.savefig(Path(root)/'model_comparison.png',dpi=150)
    plt.close(fig)
