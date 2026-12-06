# Full Dev training

Experiment: dev_fp32_seed42_20261012. Five epochs, batch 256, FP32. Test not used.

| Model | Last Val F1 | Best Val F1 | Best epoch |
|---|---:|---:|---:|
| TabCNNBaseline | 0.3960 | 0.4007 | 1 |
| FullFrequencyUNet | 0.3698 | 0.3904 | 1 |
| TruncatedFrequencyUNet | 0.3769 | 0.4037 | 1 |
| AdditiveFrequencyEncoder | 0.3744 | 0.3855 | 1 |

Full timing/memory and all epochs: report.json.
