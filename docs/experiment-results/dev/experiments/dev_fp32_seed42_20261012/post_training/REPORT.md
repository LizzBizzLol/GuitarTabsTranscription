# Dev training audit

All four models completed five epochs. CPU checkpoint audit; Test not used.

| Model | Last Val F1 | Best Val F1 | Best epoch |
|---|---:|---:|---:|
| TabCNNBaseline | 0.3960 | 0.4007 | 1 |
| FullFrequencyUNet | 0.3698 | 0.3904 | 1 |
| TruncatedFrequencyUNet | 0.3769 | 0.4037 | 1 |
| AdditiveFrequencyEncoder | 0.3744 | 0.3855 | 1 |

Sources: ../report.json, model/result.json, model/artifacts/curves.json.
Timing and memory: audit.json reports[].runtime; no missing measurements inferred.

## Images

![Epoch comparison](../model_comparison.png)

## TabCNNBaseline
![Learning curves](../TabCNNBaseline/artifacts/learning_curves.png)
![Step loss](../TabCNNBaseline/artifacts/step_loss.png)
![Before](../TabCNNBaseline/artifacts/features_epoch_000_sample_00.png)
![After epoch 5](../TabCNNBaseline/artifacts/features_epoch_005_sample_00.png)

## FullFrequencyUNet
![Learning curves](../FullFrequencyUNet/artifacts/learning_curves.png)
![Step loss](../FullFrequencyUNet/artifacts/step_loss.png)
![Before](../FullFrequencyUNet/artifacts/features_epoch_000_sample_00.png)
![After epoch 5](../FullFrequencyUNet/artifacts/features_epoch_005_sample_00.png)

## TruncatedFrequencyUNet
![Learning curves](../TruncatedFrequencyUNet/artifacts/learning_curves.png)
![Step loss](../TruncatedFrequencyUNet/artifacts/step_loss.png)
![Before](../TruncatedFrequencyUNet/artifacts/features_epoch_000_sample_00.png)
![After epoch 5](../TruncatedFrequencyUNet/artifacts/features_epoch_005_sample_00.png)

## AdditiveFrequencyEncoder
![Learning curves](../AdditiveFrequencyEncoder/artifacts/learning_curves.png)
![Step loss](../AdditiveFrequencyEncoder/artifacts/step_loss.png)
![Before](../AdditiveFrequencyEncoder/artifacts/features_epoch_000_sample_00.png)
![After epoch 5](../AdditiveFrequencyEncoder/artifacts/features_epoch_005_sample_00.png)

Feature maps show activations, not proven tonic/overtones detectors.