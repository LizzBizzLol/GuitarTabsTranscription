# GuitarTabsTranscription

[Experiment reports and training logs](docs/experiment-results/README.md)

## Dev Preparation And Laboratory Artifacts

Run `./start_process.ps1 -Task dev` to download the official SynthTab Dev ZIP,
verify SHA-1/CRC and decoded FLAC, audit exact Dev/Full overlaps, and prepare
an isolated manifest and empirical label statistics. This does not train models.
Data stays under `D:/DATA/GuitarTabsTranscription/dev`; existing Full splits
are never edited. Conflicting duplicate splits stop preparation for review.
Missing JAMS stops by default after all audio is decoded; only explicit user
approval permits excluding whole missing-annotation tracks with
`dev_workflow.py --allow-missing-annotations`. No Full labels are substituted.

Run `./start_process.ps1 -Task report` to render saved benchmark and pilot
results into Markdown and PNG under the external `reports` directory.
One-epoch pilot histories are plotted as one point, not invented curves.
Training exports epoch curves automatically under external `artifacts`.
For a future Dev run, set `artifact_examples` to the generated
`dev/validation_examples.json` to export the same sounding Val activations
before training and after epochs. No feature-map examples may come from Test.
Hooks preserve model modes and BatchNorm statistics; activations do not by
themselves prove tonic or overtone detection.

Iterations 0 through 1.2: plain PyTorch infrastructure and single-frame frequency models
for guitar audio-to-tablature research. No full training experiment has been run.
The reference implementation is https://github.com/LizzBizzLol/PP-VKL-GuitarTabs.

## Environment

Python 3.11 is the verified runtime. Install matching torch/torchaudio versions:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For NVIDIA CUDA 12.1 wheels, install torch and torchaudio from the official index:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

`torchaudio.load` uses an installed audio backend (soundfile is included).
Model construction and optimizer creation belong to the caller. Move the model
to its device before constructing the optimizer. Seed model initialization in
the caller when reproducing a fresh experiment; the training seed controls
sampling and training RNG after that initialization.

## Data contract

- Features: amplitude Mel-STFT, mono, 16000 Hz, n_fft=win_length=2048,
  hop_length=256, n_mels=256, Hann window, center=True, constant padding,
  HTK Mel scale, 0..8000 Hz, power=1.0; log10(amplitude + 1e-5).
- A frame is spaced 16 ms apart; the FFT-bin spacing is 7.8125 Hz.
- A sample has float32 features `[context_frames, 256]` and long targets `[6]`.
- Target classes: frets 0..24; silence 25. String order: 6,5,4,3,2,1
  (low E to high E in standard tuning). Alternate tuning stays in metadata.
- Context defaults to one frame. For even widths the target is the frame at
  index `context_frames // 2`. Out-of-track context is filled with -5.
- `.pt` label files contain `labels [T,6]`, the audio configuration, center,
  string_order, silence_class, tuning, group_id, audio and annotation identities.
  Old CQT/21-class label caches are incompatible and must be regenerated.

SynthTab `note_tab` JAMS time/duration values are MIDI ticks, not seconds.
The converter integrates the tempo map at 960 ticks per quarter note and samples
half-open `[onset, offset)` intervals at frame-center times. Same-fret overlaps
are merged. Different-fret overlaps, invalid tempo coverage, unsupported frets
and non-six-string annotations are rejected with file-specific diagnostics.
Very short notes containing no frame center are not represented at this grid.

## Preparing the existing SynthTab chunk

All generated data must be stored outside this repository. For example:

```powershell
python dataset.py --audio-root D:/DATA/SynthTab_Full/current_chunk --jams-root D:/DATA/SynthTab_Full/jams_midi/outall --output-dir D:/DATA/GuitarTabsTranscription/iteration0
```

This prepares each available recording and writes labels, features and a
`manifest.json` with explicit prepared/skipped records and rejection reasons.
Inspect the skipped list before using a subset. Corrupt source audio is rejected,
not repaired. No preparation is performed during import.

For SynthTab, the source-score name before `__<part number>` is the group_id.
All instrument parts, timbres and microphones of that score share a split.
Separate copies/versions of the same composition under different source-score
names need manually unified group_ids; names alone cannot detect all duplicates.
Custom data uses explicitly supplied TrackRecord group_ids.

The stable SHA-256 assignment uses seed 42 and approximate 80/10/10 thresholds.
It never splits frames. Adding a chunk preserves prior group assignments.
Small chunks may have empty splits: the loader omits those splits; training
requires nonempty train and val. Include more compositions instead of moving
groups between splits. Historical baseline scores used a different split and
feature grid and are not directly comparable to future scores on this setup.

```python
from dataset import datasets_from_manifest

datasets = datasets_from_manifest(
    "D:/DATA/GuitarTabsTranscription/iteration0/manifest.json",
    context_frames=1,
)
train_dataset, val_dataset = datasets["train"], datasets["val"]
```

Alternatively, use `prepare_track(audio_path, jams_path, group_id, labels_path,
cache_dir)` and construct `GuitarDataset(records, cache_dir, split="train")`.
Each feature tensor is cached atomically once. Memory-mapped tensors and a bounded
LRU avoid loading the full dataset into RAM. Preparation needs memory for one
whole track. Frame-count/config/audio mismatches fail instead of truncating.
File identity uses absolute path, size and nanosecond modification time; do not
modify files while preserving their timestamps. Regenerate after relocating data.

## Frequency U-Net models (iteration 1)

```python
from models import FullFrequencyUNet, TruncatedFrequencyUNet
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
model = FullFrequencyUNet().to(device)
# Alternative: TruncatedFrequencyUNet(pool_bins=8).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

Both models take `[B,1,256]` from `GuitarDataset(context_frames=1)` and return
raw logits `[B,6,26]`, strings 6 to 1. All convolutions operate on frequency;
multiple time-context frames are rejected, not treated as input channels.
The common encoder has three Conv1d(3, padding=1)-BatchNorm-ReLU blocks with
channels 32/64/128 and MaxPool1d(2) after each. Pre-pool skip widths are
256/128/64, and the final pooled bottleneck width is 32.

The full model upsamples with three ConvTranspose1d(2, stride=2) layers,
concatenates corresponding skips, and applies Conv-BN-ReLU blocks with
128/64/32 channels. Flatten produces 8192 features for six separate Linear heads.
The truncated model has no decoder: AdaptiveAvgPool1d(8) on each skip produces
1792 concatenated features for its six heads. Pooling to eight positions retains
coarse frequency location, unlike global averaging. Constructors accept
`n_mels` (a multiple of eight) and three positive `channels`; `pool_bins` must be
positive and not exceed the deepest skip width (`n_mels // 4`). Encoder weights
are independent between model instances. Changing architecture requires a new
checkpoint directory. Use the `train_model` call below without adapters.

## Additive frequency encoder (iteration 1.1)

```python
from models import AdditiveFrequencyEncoder

model = AdditiveFrequencyEncoder(n_mels=256).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

The input/output contract and training API are unchanged. Conv-BN-ReLU blocks
use fixed channels 64/128/256, kernel 3 and padding 1. Only the first two blocks
are followed by MaxPool1d(2). Pooled skips have shapes `[B,64,128]` and
`[B,128,64]`; the third block produces `[B,256,64]`. The 1x1 projections
`proj1_to_3` (64 to 256, stride 2) and `proj2_to_3` (128 to 256, stride 1)
align these skips with the third output. Their elementwise sum is flattened
without extra pooling and sent to six independent 26-class Linear heads.

Addition has no trainable parameters and retains 256 channels. Concatenating
the same three projected maps would produce 768 channels: the six heads would
need 7,667,712 weights instead of 2,555,904, with 156 biases in either case.
The projections themselves add 49,664 parameters including biases. The complete
default model has **2,730,140 parameters**, more than either earlier U-Net;
addition is cheaper than matched-map concatenation, not necessarily cheaper than
a different architecture. Use a separate checkpoint directory for this model.
`n_mels` must be a positive multiple of four. As with ordinary BatchNorm,
training needs more than one value per channel: the smallest `n_mels=4` requires
batch size greater than one, though batch-one inference works in eval mode.

## Sequential baseline (iteration 1.2)

```python
from models import TabCNNBaseline

model = TabCNNBaseline(n_mels=256).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

This is the specified **1D Log-Mel baseline**, not an exact reproduction of the
original TabCNN. It has no skip connections, projections or branch merging.
The first two blocks are Conv1d(3, padding=1)-BatchNorm-ReLU-Dropout(0.25),
with channels 32 then 64 and unchanged frequency width. The third block is
Conv1d(64,128,3,padding=1)-MaxPool1d(2)-BatchNorm-ReLU-Dropout(0.25), in that
order. Flatten of `[B,128,128]` gives 16384 features for six independent heads.
`n_mels` must be positive and even; at the minimum width of two, training needs
batch size greater than one for BatchNorm. Dropout is disabled in eval mode.

All four models have the same `forward(x)` contract and work directly with
`GuitarDataset(context_frames=1)`, `GuitarTabLoss` and `train_model`.
Defaults, including all trainable weights and biases:

| Model | Input | Raw logits | Parameters |
| --- | --- | --- | ---: |
| FullFrequencyUNet | `[B,1,256]` | `[B,6,26]` | 1,492,764 |
| TruncatedFrequencyUNet | `[B,1,256]` | `[B,6,26]` | 311,196 |
| AdditiveFrequencyEncoder | `[B,1,256]` | `[B,6,26]` | 2,730,140 |
| TabCNNBaseline | `[B,1,256]` | `[B,6,26]` | 2,587,548 |

Exact CPU mid-epoch resume is tested for all four default architectures with
Adam, including Dropout RNG and BatchNorm buffers. Each architecture needs its
own checkpoint directory. These smoke tests are not real-data quality benchmarks.

## Loss and training

Supply an ordinary torch.nn.Module returning **raw logits `[B,6,26]`**;
do not apply softmax. The loss is the sum of six independent CrossEntropyLoss
terms, each averaged over the batch after per-class weighting. We use a fixed
batch denominator, so silence weighting also reduces all-silent batch gradients.
Default silence_weight=0.1 and fret weights=1 are initial settings, not a claim
that silence collapse has been eliminated for an untested architecture.
Keep all silent frames and select weights using validation only.

```python
from train_utils import train_model

# model and optimizer are constructed by the caller.
history = train_model(
    model, optimizer, train_dataset, val_dataset,
    num_epochs=10, batch_size=64, device="auto",
    checkpoint_dir="D:/DATA/GuitarTabsTranscription/runs/my_experiment",
)
```

Validation reports weighted loss, micro F1 over active string/fret positions,
accuracy restricted to active reference targets and reference/predicted silence
ratios. Wrong frets count as both a false positive and false negative. All-silent
prediction on active targets gives active F1=0, even with high overall accuracy.
Empty active sets produce F1=0. Test is reserved for final evaluation and is
rejected as an input to train_model. Data groups must be disjoint.

## Checkpoints

Every successful optimizer step and completed epoch atomically replaces
`last_checkpoint.pt`. The file contains model/optimizer states, zero-based epoch,
next_batch, global_step, current_loss, partial-epoch statistics, validation
history, Python/NumPy/Torch/CUDA RNG states, loss configuration and run signature.
The signature binds datasets, context, batch size, shuffle seed, model structure,
optimizer settings and device. num_epochs is a total budget and may be increased
on resume. A completed budget returns the saved history without additional steps.

Resume happens automatically if the file exists. A deterministic batch sampler
reconstructs the epoch permutation and begins at next_batch; it does not replay
earlier optimizer steps. num_workers=0 and independent loader generators isolate
loading from model RNG. `on_batch(epoch,batch,global_step,loss)` can log or interrupt
after a committed checkpoint; it must not alter the model, optimizer or RNG.
No scheduler, AMP, random augmentation, gradient accumulation or distributed
training is provided in iteration 0.

Interruption during a batch recovers the last persisted optimizer step. Saving
errors stop training and preserve the prior checkpoint. Corrupt/incompatible
checkpoints raise an error; they never silently restart training. Use a different
run directory for a different model/data setup. Exact CPU resume is verified;
GPU operations may be nondeterministic, and bitwise equivalence across devices
or library versions is not promised. Use trusted `.pt` files only (weights-only
loading is enabled).

## Inspecting a frame and feature maps

```python
from visualizer import plot_spectrogram_frame, extract_feature_maps, plot_feature_maps

frame, targets = train_dataset[0]  # [1,256], [6]
fig, ax = plot_spectrogram_frame(frame)
fig.savefig("D:/DATA/GuitarTabsTranscription/input_frame.png", dpi=150)
maps = extract_feature_maps(model, frame.unsqueeze(0).to(device))
fig, axes = plot_feature_maps(maps, sample_index=0)
fig.savefig("D:/DATA/GuitarTabsTranscription/feature_maps.png", dpi=150)
```

Functions do not call `show` or save automatically. Close returned figures with
`matplotlib.pyplot.close(fig)` when done; for headless execution select Matplotlib
`Agg` before importing the visualizer. Default hooks capture `encoder.0` and
`encoder.2` after ReLU: `[B,32,256]` and `[B,128,64]` for the U-Nets;
`[B,64,256]` and `[B,256,64]` for AdditiveFrequencyEncoder. The additive model
has no pooling after its third block.
For TabCNNBaseline the corresponding maps are `[B,32,256]` and `[B,128,128]`;
hooks see the complete blocks, including Dropout (disabled during extraction).
Pass distinct names from `model.named_modules()` via `layer_names` to inspect
other tensor-valued `[B,C,F]` layers. The input must already match the model device.
Extraction uses eval/no-grad, removes hooks even on failure, restores each
module's prior mode and returns independent CPU copies. Each heatmap has its own
activation scale; the horizontal axis is feature-map position, not physical Hz.
Random weights do not establish tonic or overtone detectors. Such interpretation
requires trained weights and comparison against annotated audio.

## SynthTab Training Workflow

See [TRAINING_PLAN.md](TRAINING_PLAN.md) for the Russian checklist, disk budget,
and [DATA_REVIEW.md](DATA_REVIEW.md) for the first chunk's audited exclusions
and exact duplicate-composition grouping. `review_synthtab.py --chunk
lespaul_clean_both` reproduces the read-only audit with its own monitor. The
external alias review is pinned by SHA-256 in the config; its resolved mapping
is included in preparation/experiment signatures. No fuzzy title merging occurs.
See the training plan for
commands and explicit chunk transitions. `training_config.json` selects chunks;
new downloads are disabled until official metadata and the full disk budget are
confirmed. No download or training starts automatically.

```powershell
./start_process.ps1 -Task dashboard
./start_process.ps1 -Task verify -Chunk lespaul_clean_both
# After reviewing verification.json:
./start_process.ps1 -Task prepare -Chunk lespaul_clean_both
# May run alongside first-chunk preparation; verifies automatically after extraction:
./start_process.ps1 -Task ingest -Chunk peregrine_clean_neck
# Prepare all enabled chunks before the fixed queue:
./start_process.ps1 -Task pilot
./start_process.ps1 -Task queue
```

The dashboard is read-only at http://127.0.0.1:8765. Background processes survive
closing the tab. The Active tab lists only running/waiting processes; terminal
runs move to History with expandable details, start/end times and durable final
snapshots. Abrupt worker disappearance also produces a history error. Selected
tabs and expanded details survive refresh; completion notifications remain active
on either tab. Public SynthTab Box sources resolve the canonical shared name
without storing tokens. Where Box omits ETag, resume requires an unchanged
official version/size/SHA-1 and a full final SHA-1 check. Other providers retain
the original strict HTTP-validator policy. Only downloads run automatically when
explicitly started; chunk extraction and training remain separate actions.
Each stage writes atomic status/heartbeat, events and separate
logs. Resource leases permit data work on distinct chunks, reject competing
writers on the same chunk, and keep pilot/training/evaluation exclusive. Ingest
holds its chunk lease across extraction and verification; errors stop the chain.
The older global lock is respected without restarting a running legacy worker.
For ingest, stop its parent monitor directory to stop the whole chain.
Each stage writes
stdout/stderr below the external data root. `experiment_runner.py stop
--monitor-dir <directory>` requests a graceful stop. Repeating the same command
resumes saved progress. Real SynthTab integrity checks and GPU pilot are not
covered by synthetic acceptance fixtures.

`train_model` additionally accepts `checkpoint_every_steps` (default 1),
`checkpoint_every_seconds`, `should_stop`, logging callbacks, `anchor_dataset`,
and explicit `stage_from`/`previous_epochs`. Normal resume remains signature-checked.
The runner uses 1000 steps / 300 seconds, saves best active-F1 and last separately,
and carries only completed last checkpoints into the next chunk.

## Bounded Performance Diagnostics

```powershell
.\start_process.ps1 -Task profile
```

The exclusive diagnostic parent measures initialization, 16 CPU batches,
16 preloaded GPU steps (four warmups), and 64 full steps. It compares the
default loader with 64 mmap entries bounded by 2 GiB and identity-guarded
validation reuse. API defaults remain unchanged. Initial validation and epoch
boundary checks remain mandatory; audio, label, annotation or feature-cache
changes invalidate reuse. Cache settings do not change frames or sampler order.

The same initial weights and batches are then measured for all four models
sequentially and in two isolated process pairs. Only children of the live
exclusive diagnostic parent may share the GPU. Failed pairs are stopped and
joined. A recommendation requires at least 15% shorter total wall time,
identical final weights, no OOM and at least 512 MiB free GPU memory.

Reports, job definitions and logs live under the external `diagnostics/` and
`monitors/profile/` directories. A successful optimization requires at least
10% shorter full-pass time, identical weights and acceptable RAM usage; it
triggers a new bounded pilot, never main training or downloading. The selected
configuration is saved beside the report. Stop the parent with the existing
`stop --monitor-dir` command. Pilot throughput is not a reliable full-dataset
deadline: its 16-group working set may fit the cache when the full dataset does not.

The verified run `1791734889002143100` reduced the measured baseline full pass
from 132.685 to 24.065 seconds with validation reuse. Four sequential diagnostic
processes took 187.195 seconds versus 105.639 seconds for two pairs (43.6% less).
All final state-dict tensors matched exactly; no OOM occurred. The successful
repeat pilot `1791735492669149100` also matched previous weights, BN buffers,
optimizer state and history. Its selected loader settings are pinned in
`training_config.json`; normal queue execution is still sequential. See
`TRAINING_PLAN.md` for tentative forecasts and their working-set limitation.

## Sequential Acceleration Matrix

```powershell
.\start_process.ps1 -Task benchmark
python experiment_runner.py stop --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\benchmark\all
```

This standalone diagnostic queue tests all four architectures, one child at a
time, on indices sampled from the entire first Train split. Every run uses 4096
warmup and 16384 measured frames; 8192 deterministic Val frames are separate.
It compares LRU8, LRU64, validation reuse, track-grouped batch fetching and
lossless packed mmap shards, then batch sizes 256/512/1024 with FP32 and FP16 AMP.
Production configurations and checkpoints are never modified.

External `benchmarks/<identity>/` stores jobs, results and restart receipts.
Packing retains original caches, checks space with a 100 GiB reserve, uses
1 GiB payload shards and an independent 2 GiB mmap LRU, and publishes its
manifest only when complete. Source/file changes reject reuse. Completed
results require matching code, configuration, data identities and result digest.
Incomplete measurements restart from initial weights; packed completed shards
are reused. OOM/unsupported deterministic kernels produce explicit ineligible
rows and allow the next job; other failures stop the queue.

Loader acceptance requires exact examples/model/optimizer equivalence and at
least 10% shorter aggregate measured time, with RAM below 6 GiB per process.
Batch size and AMP comparisons are separate numerical experiments, not quality
guarantees. They require finite values, at least 10% gain and 512 MiB free VRAM
for a recommendation. No main training, Test evaluation or download is started.

## Verification Suite

`TruncatedFrequencyUNet` computes adaptive pooling with the same floor/ceil
frequency bins using slice means. This preserves feature sizes and state-dict
keys while supporting strict deterministic CUDA backward. Pooling values can
differ from the native kernel by floating-point roundoff, not by bin layout.

Each pilot attempt has a nanosecond identifier and a separate report in
`pilot_results/<attempt>.json`; `pilot_result.json` points to the latest success.
The source-budget task measures acoustic tensor payload from verified frame
counts, adds 5% overhead, and keeps a conservative budget for the next cache.
It does not start a download or modify annotation acceptance.

```powershell
python -m unittest discover -s tests -v
```

The acceptance suite uses disposable audio/JAMS fixtures and small test-only
models. It checks feature math, tempo changes and note boundaries, whole-score
splits, context padding, metadata mismatches, active metrics, exact CPU resume
with dropout and Python/NumPy randomness, epoch-boundary interruption, corrupted
checkpoints and atomic-save failure. Test architectures are not production models.
# Dev Pilot

Run the isolated, bounded Dev pilot with:
`start_process.ps1 -Task dev_pilot -Config D:\DATA\GuitarTabsTranscription\dev\training_config.proposed.json`.
It trains fresh copies of all four models sequentially for one short pass,
verifies first-step resume and completed-budget restore, and exports curves
and fixed Val feature maps. Results live outside Git in `dev/pilots/<attempt>`.
Full results are preserved. No Test or main training is launched.

## Full Dev Training

Use `start_process.ps1 -Task dev_train -Config D:\GuitarTabsTranscription\dev_training_config.json -ExperimentId dev_fp32_seed42_20261012`.
The isolated queue admits only a compatible Dev pilot and trains fresh copies
of all four models for five full epochs, batch 256 FP32. The same experiment ID
resumes committed progress; changed code/config/data is rejected. Test is not
opened. Results, epoch graphs, fixed Val activations and measured step losses
are stored outside Git under `dev/experiments/<experiment_id>`.

## Диагностика После Dev

Панель запускается до диагностической очереди:

```powershell
.\start_process.ps1 -Task dashboard -Config D:\GuitarTabsTranscription\dev_training_config.json
.\start_process.ps1 -Task dev_diagnostics -Config D:\GuitarTabsTranscription\dev_training_config.json -ExperimentId dev_fp32_seed42_20261012 -AttemptId valya_20261014
```

Повтор той же команды использует проверенные завершенные задачи; незавершенная
задача повторяется целиком. Изменение кода, входов или настроек требует нового
AttemptId. Монитор: http://127.0.0.1:8765. Все проверки имеют секундный heartbeat,
события и отдельные stdout/stderr; очередь работает под эксклюзивной блокировкой.

```powershell
.\.venv\Scripts\python.exe experiment_runner.py stop --config dev_training_config.json --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\dev_diagnostics\all
```

Результаты: внешний каталог `dev/diagnostics/<AttemptId>` под корнем данных.
`Diagnostics_Valya.pdf` содержит метрики по струнам и объяснения; `image_index.json`
сопоставляет PNG с JSON-источниками. Используются только Train/Val и сохраненные
best/last модели: optimizer steps, Test и изменения архитектур не выполняются.
Маскирование показывает изменение logit исходно выбранного класса, не доказанные
детекторы тоник/обертонов. Следующие опыты и U-Net++/LinkNet согласуются отдельно.

## Параллельная CPU-Подготовка

```powershell
.\start_process.ps1 -Task research_prepare -Config D:\GuitarTabsTranscription\dev_training_config.json -AttemptId research_20261015_v4
```

Три отдельных CPU-процесса готовят предлагаемые протоколы GuitarSet, спецификации
1D U-Net++/LinkNet и индекс существующих материалов лабораторной. Ни обучение,
ни оценка, ни назначение новых splits не выполняются. Команда допускается параллельно
с текущим GPU-экспериментом, поскольку только читает закрепленные исходники.
Мониторы обновляются раз в секунду, каждому ребенку доступны два CPU-потока
и не больше 2 ГиБ памяти; резерв диска 100 ГиБ. Результаты находятся вне Git
под `research/<AttemptId>`: общий REPORT.pdf, Markdown, PNG и локальный HTML-индекс.
Для повторного использования нужна та же попытка, код и подписи входов.
Изменение результатов или входов вызывает ошибку, а не молчаливый пересчет.

```powershell
.\.venv\Scripts\python.exe experiment_runner.py stop --config dev_training_config.json --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\research_prepare\all
```

Остановка подготовительной очереди не останавливает независимое Dev-обучение.
Production-классы U-Net++/LinkNet здесь не добавляются. PDF требует визуальной
проверки после завершения сборки; соответствующий флаг находится в pdf_checks.json.

## Очередь Контроля Регуляризации

```powershell
.\start_process.ps1 -Task dev_regularization_trial -Config D:\GuitarTabsTranscription\dev_regularization_config.json -ExperimentId dev_wd0001_seed42_20261015-night
```

Этот отдельный процесс сначала ждет успешного завершения текущего LR-эксперимента
и его отчета, затем занимает обычную эксклюзивную GPU-блокировку. Для каждой
из четырех моделей: новые совпадающие с LR-опытом веса seed42, Adam lr=0.0003,
weight_decay=0.0001, пять полных эпох, batch256 FP32. Меняется только weight decay;
это coupled L2 в Adam, не AdamW. Test и GuitarSet не используются.
Очередь не продолжает работу при ошибке/остановке/исчезновении предшественника.
Собственные checkpoint, histories, PNG и сравнительный PDF сохраняются вне Git
в `dev/experiments/<ExperimentId>`. Повтор продолжает общий бюджет, не добавляет
еще пять эпох. Batch при OOM не уменьшается. Секундные мониторы, остановка и
периодические checkpoint соответствуют текущему LR-запуску.

```powershell
.\.venv\Scripts\python.exe experiment_runner.py stop --config dev_regularization_config.json --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\dev_regularization_trial\all
```

Эта команда отменяет только дополнительную очередь, не нынешний LR-опыт.
19:00 15 октября - ориентир возвращения Лизы, не автоматический обрыв обучения.

Краткая воспроизводимая сводка трех завершенных Dev-опытов:
`summarize_dev_results.py --root D:\DATA\GuitarTabsTranscription --output D:\DATA\GuitarTabsTranscription\reports\dev_controls_20261015`.
Команда выполняет только CPU-аудит 24 checkpoint и сохраненных confusion matrices,
проверяет подписи и экспортирует двухстраничный PDF/PNG/Markdown с JSON-источниками.
Монитор: `monitors/report/dev_controls_20261015`; повторного inference или обучения нет.

### Внешняя оценка GuitarSet

`guitarset_evaluate` оценивает восемь замороженных best-checkpoint LR/WD,
выбранных только по Dev Val, без optimizer и без SynthTab Test:

```powershell
.\start_process.ps1 -Task guitarset_evaluate -AttemptId guitarset_external_20261015
```

Результаты: `D:\DATA\GuitarTabsTranscription\guitarset\evaluations\<attempt>`.
Повтор с тем же attempt продолжает по завершённым трекам только при совпадении
подписей кода, настроек, источников и checkpoint. Ошибка/OOM останавливает очередь.
`report.json` содержит сводку, `tracks/*.json` и `result.json` каждого варианта -
проверяемые receipts с полями identity/value/sha256. `listen.html` открывает аудио,
разметку, прогнозы и карты активаций; REPORT.pdf - краткий отчёт.
Монитор на http://127.0.0.1:8765/ обновляется раз в секунду.
После просмотра результатов GuitarSet не считается нетронутым набором для
дальнейшего подбора. Bootstrap по композициям не заменяет несколько train seed.

### Пилоты U-Net++ И LinkNet

`FrequencyUNetPlusPlus` и `FrequencyLinkNet` - 1D-адаптации закреплённых
спецификаций, не точные реплики 2D-статей. Вход `[B,1,256]`, выход `[B,6,26]`;
число параметров соответственно 2 054 620 и 2 278 204. Шесть независимых голов,
без softmax; hooks `encoder.0` и `encoder.2` совместимы с visualizer.

```powershell
.\start_process.ps1 -Task dev_architecture_pilot -Config .\dev_architecture_config.json -AttemptId architectures_20261015
```

Очередь: полный набор тестов → проверка Dev/packed и прежних индексов → U-Net++ →
LinkNet → отчёт. Один проход 32768 Train/8192 Val, seed42, Adam LR=.0003, WD=0,
batch256, FP32. При OOM обе модели повторяются с нуля с общим меньшим batch;
старые попытки сохраняются. Каждый пилот проверяет stop после первого шага,
resume и отсутствие повторного обучения завершённого бюджета.
Результаты отдельно: `D:\DATA\GuitarTabsTranscription\dev\architecture_pilots\<attempt>`.
Тот же attempt восстанавливается только при совпадении подписей кода/данных/настроек.
Пилотные веса не используются в большом эксперименте. Основное обучение,
GuitarSet и Test не запускаются. Штатная остановка:

```powershell
.\.venv\Scripts\python.exe experiment_runner.py stop --config dev_architecture_config.json --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\dev_architecture_pilot\all
```

### Полное Обучение Двух Новых Архитектур

```powershell
.\start_process.ps1 -Task dev_architecture_train -Config .\dev_architecture_training_config.json -ExperimentId dev_architectures_lr0003_seed42_20261015
```

Отдельный CLI `dev_architecture_train.py` не меняет закреплённые модули пилота.
Очередь: полный suite → допуск по пилотам → U-Net++ → LinkNet → CPU-аудит →
best/last на полном Dev Val → два best на GuitarSet → шестимодельный отчёт.
Пять полных эпох, свежие seed42 веса (снимок initial_weights.pt), Adam LR=.0003,
WD0, batch256, FP32, без AMP/scheduler/early stopping. Используются прежние
Dev Train/Val и packed-кэш. Пилотные веса не загружаются для обучения.
Last каждые1000 шагов/300с, после эпохи и остановки; best только по Dev Val F1.
Тот же experiment_id продолжает общий бюджет, не добавляет ещё пять эпох.
Ошибка/OOM останавливает очередь; автоматического уменьшения batch нет.

```powershell
.\.venv\Scripts\python.exe dev_architecture_train.py --config dev_architecture_training_config.json --experiment-id dev_architectures_lr0003_seed42_20261015 --stop
```

Монитор: `monitors/dev_architecture_train/all`, обновление1с. Процесс временно
запрашивает запрет автоматического сна системы; глобальный power plan не меняется,
ручной сон или выключение этим не запрещены. Закрытие панели не останавливает GPU.
Результаты отдельно в `dev/experiments/<experiment_id>` и
`guitarset/evaluations/guitarset_<experiment_id>`. Старые восемь GuitarSet-вариантов
не пересчитываются и не перезаписываются. Основное сравнение - шесть моделей без WD;
контроль WD=.0001 отдельно. Другие seed, Full и SynthTab Test не запускаются.
