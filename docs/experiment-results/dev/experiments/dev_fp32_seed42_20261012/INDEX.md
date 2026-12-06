# Training artifacts

model_comparison.png: all actual epoch metrics, sourced from each model/artifacts/curves.json.
Each model/artifacts includes learning_curves.png, step_loss.png (../step_loss.jsonl),
and features_epoch_000..005_sample_*.png with example metadata in example_*.json.
Feature maps are activations, not proven tonic/overtone detectors.
report.json includes all epochs, last/best metrics, phase timing and peak memory.
experiment.json pins code, configuration, sources and accepted pilot. Test not used.
