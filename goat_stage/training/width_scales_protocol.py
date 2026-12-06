"""The fixed GuitarSet width and scale comparison."""
from math import ceil

ID = 'guitarset_mamba_width_scales_20261129'
MODEL = 'TruncatedFrequencyUNet'
WIDTHS = (128, 1792)
SCALES = ('all', 'deep')
FOLDS = (1, 2, 3, 4, 5)
SEEDS = (42, 43, 44)
BATCHES = (16, 8, 4, 2, 1)
WINDOW, CORE, EPOCHS = 33, 17, 5
CAP, ADMISSION = 36 * 3600, 34 * 3600
MARGIN = 1.3
ROLES = ('train', 'val', 'test')
# Fit order is compact first, then full width.
FITS = tuple((fold, width, scale, seed) for width in WIDTHS for fold in FOLDS
             for seed in SEEDS for scale in SCALES)


def fit_key(fold, width, scale, seed):
    return f'fold{fold:02d}_w{width}_{scale}_s{seed}'


def batch_counts(rows, size):
    return {role: ceil(sum(ceil(r['frames']/CORE) for r in rows if r['split'] == role)/size)
            for role in ROLES}


def estimate(batches, pilot):
    train_step = pilot['training_step_p75']
    evaluation_step = pilot['validation_batch_seconds']
    return dict(fit=EPOCHS*(batches['train']*train_step + batches['val']*evaluation_step) + 90,
                evaluate=sum(batches.values())*evaluation_step + 60)
