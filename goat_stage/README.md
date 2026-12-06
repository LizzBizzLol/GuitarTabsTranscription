# GOAT: Three Fresh Backbones And Temporal Mamba

Approved by Lisa on 2026-10-21. Experiment: `goat_mamba_20261021`.
This supersedes the historical GOAT hold only for this separate experiment.
The completed GuitarSet queue and its budget remain unchanged and paused.

## Implementation Status

Implemented: isolated parser dependencies, pinned preparation identity,
read-only annotation audit, safe CRC extraction with receipts, streaming audio
decode, quarantine, preliminary score-component split, persistent separate
GPU ledger and monitored CPU runners. Admission tests are in `tests/`.

Not implemented or authorized to run before data admission: production GPU
runner, WSL Mamba installation and compatibility tests, features, pilots, base
training, head training, search, final Test evaluation and final scientific report.
The preliminary split is NOT a training manifest: cross-item PCM grouping and
visual review are still required even when annotation correspondence passes.

## Registered Scientific Plan

- Real DI plus five existing amp versions; exclude synthesized GP audio.
- Mono 16 kHz, 256 Mel bins, 16 ms hop; six strings by 26 classes.
- Fresh TabCNNBaseline, FullFrequencyUNet, TruncatedFrequencyUNet; no old weights.
- Preserve author Test (seven player1 recordings, not unseen performers).
  Train-derived Val: 20% independent score/duplicate groups, ordered SHA-256,
  seed42. Merge audio versions and exact duplicate/score components; exclude
  Test-connected Train/Val. Whole-item quarantine, no guessed string labels.
- Base seed42, five full epochs, Adam LR .0003 WD0, batch256 FP32,
  silence weight .1, context1; no AMP/scheduler/early stopping. Best by Val only.
- Pin three best SHAs. Freeze weights/BN; frozen Dropout disabled.
  Baseline: last Conv features pooled to eight frequency positions.
  Full: decoder output pooled to eight positions, retaining decoder/skips.
  Truncated: existing pooled encoder concatenation. Compact FP32 cache.
- Each backbone: paired pointwise and bidirectional Mamba-1 heads on identical
  features and target order. Linear128 + LayerNorm adapter; two residual Mamba
  blocks per direction, d_state16/d_conv4/expand2; concatenate, six heads.
  Train adapter/new heads/Mamba only; no language-model pretrained weights.
- Heads: ten epochs, AdamW LR .0003 WD0, dropout .1, seed42, no AMP/scheduler.
  Window65, central17 targets, microbatch16 blocks. Mask padding targets;
  cover each target once, repeat edge features, never cross recordings,
  reset Mamba state between windows. T1 resets each target independently.
- Winner: Val macro-item active F1, audio versions averaged before items.
  Also DI/amp/pooled/per-string metrics. Winner windows33/129/257, reuse65;
  same targets/update. Include same-capacity T1 control.
- At selected window, LR {.0001,.0003,.001} x WD {0,.0001}; deduplicate runs,
  honor official no-weight-decay flags. F1 tie <=.002: shorter window then
  lower measured cost. Final head and matched pointwise repeats seed43/44
  share frozen backbone; not independent backbone replication.
- Pin final checkpoints/comparison registry before a single final Test phase.
  No subsequent Test-driven tuning. Paired bootstrap1000 seed42 by independent
  item/duplicate components, training-seed variability separate.

## Gates And Resources

Official Mamba-1 in isolated WSL2, pin version before compatibility test.
Verify CUDA forward/backward, GTX1660Ti memory and determinism. No driver
change, reboot or weakening determinism without Lisa's separate agreement.
One CUDA worker under shared Windows lease including WSL; RAM <=6 GiB,
mmap <=2 GiB, disk reserve100 GiB. Heartbeat1s and independent logs.
Checkpoint1000 steps/300s/epoch/stop; exact data/code/backend/config resume.

New hard budget72 active GPU-hours, no old-budget transfer. Admission:
used +1.3*measured remaining forecast +evaluation allowance <=66h, six hours
reserve. Stop safely at hard limit; never silently reduce search/epochs/batch.
Final artifacts JSON/Markdown/PNG/WAV/PDF with sources, real curves and cost;
visually check every PDF page. Pause the new GOAT automation on completion.

## Commands

Current main entrypoint: `python -u -m goat_stage.training.supervision_resume --resume`.
This registered supervision-only extension keeps original queue/worker/backend
hashes and checkpoint identities unchanged, repairing Windows shared JSON reads.
Cross-platform probe:1000 WSL writes and10337 Windows reads;61CPU tests passed.
Results: `training_graphs_v3`; backend: `official_reference_graphs`.
Safe stop: `python -m goat_stage.training.supervision_resume --stop`.
Resume only matching registration after diagnosing the stop reason.
The interrupted v1 attempt remains separate; its time stays in the72h ledger.
Admission forecast38.7066h includes30% margin and1h evaluation;56CPU tests passed.
Heartbeat `goat-mamba` checks every30minutes; `u-net-linknet` stays paused.

Run from `D:\GuitarTabsTranscription` with the existing Python executable:

```powershell
python -m unittest discover -s goat_stage/tests -v
python -m goat_stage.prepare --inspect-only
python -m goat_stage.prepare
python -m goat_stage.prepare --stop
python -m goat_stage.tools.admission_report
```

Monitor: http://127.0.0.1:8765 (loopback only).
Results: `D:\DATA\GuitarTabsTranscription\goat\goat_mamba_20261021`.
No GPU stages run merely by invoking the preparation or review runners.
