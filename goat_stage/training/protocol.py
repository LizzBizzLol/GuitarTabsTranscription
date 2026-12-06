"""Val-only selection and paired independent-component bootstrap."""
from itertools import combinations
import math
import numpy as np


def select_best(candidates,tolerance=.002):
    if not candidates or any(not math.isfinite(c['score']) for c in candidates):
        raise ValueError('Finite Val candidates required')
    maximum=max(c['score'] for c in candidates)
    tied=[c for c in candidates if maximum-c['score']<=tolerance+1e-12]
    return min(tied,key=lambda c:(c.get('window',65),c['cost_seconds'],c['id']))


def paired_bootstrap(comparisons,repeats=1000,seed=42):
    if not comparisons: raise ValueError('No registered Test comparison')
    names=sorted(comparisons)
    items=set(comparisons[names[0]])
    if any(set(comparisons[name])!=items for name in names): raise ValueError('Unpaired Test item coverage')
    groups={}
    for item in sorted(items):
        group=comparisons[names[0]][item]['group']
        if any(comparisons[name][item]['group']!=group for name in names): raise ValueError('Component identity differs')
        groups.setdefault(group,[]).append(item)
    if not groups: raise ValueError('No independent Test component')
    keys=sorted(groups); rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(keys),size=(repeats,len(keys)))
    samples={name:[] for name in names}
    for draw in draws:
        selected=[item for index in draw for item in groups[keys[index]]]
        for name in names: samples[name].append(float(np.mean([comparisons[name][item]['active_f1'] for item in selected])))
    pairs=[]
    for first,second in combinations(names,2):
        delta=np.asarray(samples[first])-np.asarray(samples[second])
        pairs.append(dict(first=first,second=second,
            mean_difference=float(np.mean([comparisons[first][i]['active_f1']-comparisons[second][i]['active_f1'] for i in sorted(items)])),
            percentile_95_interval=np.percentile(delta,[2.5,97.5]).tolist()))
    return dict(repeats=repeats,seed=seed,unit='independent_item_duplicate_component',paired=True,
                independent_groups=len(groups),items=len(items),pairs=pairs,
                limitation='Few retained Test components and incomplete masks; training-seed variability is separate')
