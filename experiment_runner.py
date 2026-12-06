"""CLI for monitored SynthTab stages. No task starts merely by importing this file."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.utils.data import Dataset

import models
from audio_utils import atomic_json_save, external_path, file_identity
from dataset import datasets_from_manifest
from process_monitor import Monitor, alive, require_space
from synthtab_tools import download, extract, prepare, verify
from train_utils import GuitarTabLoss, evaluate_model, train_model
from workflow_lock import workflow_lease

MODEL_ORDER = ("TabCNNBaseline", "FullFrequencyUNet", "TruncatedFrequencyUNet", "AdditiveFrequencyEncoder")


@contextlib.contextmanager
def stage_logs(directory):
    with (directory / "stdout.log").open("a", encoding="utf-8") as out, (directory / "stderr.log").open("a", encoding="utf-8") as err:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                yield
            except BaseException:
                traceback.print_exc()
                raise


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    external_path(config["root"])
    if config.get("group_aliases_review"):
        review_path = external_path(config["group_aliases_review"])
        payload = review_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != config.get("group_aliases_review_sha256"):
            raise ValueError("Group-alias review changed; review and explicitly pin its SHA-256 again")
        review = json.loads(payload)
        if not review.get("complete"):
            raise ValueError("Completed group-alias review required")
        aliases = dict(config.get("group_aliases", {}))
        for source, target in review["suggested_group_aliases"].items():
            if source in aliases and aliases[source] != target:
                raise ValueError(f"Conflicting group alias: {source}")
            aliases[source] = target
        config["group_aliases"] = aliases
    aliases = config.get("group_aliases", {})
    if not isinstance(aliases, dict) or any(
        not isinstance(source, str) or not source.strip() or not isinstance(target, str)
        or not target.strip() or source == target or target in aliases
        for source, target in aliases.items()
    ):
        raise ValueError("Group aliases must be nonempty names with direct canonical targets (no chains)")
    if config.get("seed") != 42 or config.get("epochs") != 5 or config.get("device") not in ("cuda", "cpu"):
        raise ValueError("Expected seed=42, epochs=5, device=cuda (cpu for testing)")
    ids = [chunk["id"] for chunk in config["chunks"]]
    if len(set(ids)) != len(ids) or not ids or any(not i or Path(i).name != i or i in (".", "..") for i in ids):
        raise ValueError("Chunk IDs must be unique path-safe names")
    return config


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


class PilotDataset(Dataset):
    def __init__(self, dataset, groups, limit):
        self.dataset, self.split = dataset, dataset.split
        ordered = sorted(dataset.group_ids, key=lambda group: hashlib.sha256(f"42:{group}".encode()).digest())[:groups]
        self.group_ids = frozenset(ordered)
        ranges = []
        # Keep frame ownership intact, then spread the capped sample over selected tracks.
        start = 0
        for record, end in zip(dataset.records, dataset._offsets[1:]):
            if record.group_id in self.group_ids:
                ranges.append((start, end))
            start = end
        if not ranges:
            raise ValueError("No pilot frames")
        total = sum(end - start for start, end in ranges)
        positions = iter(range(0, total, max(1, math.ceil(total / limit))))
        position = next(positions, None)
        self.indices, offset = [], 0
        for start, end in ranges:
            while position is not None and position < offset + end - start:
                self.indices.append(start + position - offset)
                position = next(positions, None)
            offset += end - start
        self.checkpoint_signature = hashlib.sha256(json.dumps([dataset.checkpoint_signature, self.indices]).encode()).hexdigest()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def assert_unchanged(self):
        self.dataset.assert_unchanged()


def chunk_datasets(chunk, config, *, include_test=False):
    manifest = json.loads(Path(chunk["manifest"]).read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise ValueError("Preparation must be complete before training")
    if manifest.get("skipped") and not chunk.get("accept_rejected_annotations", False):
        raise ValueError("Review annotation refusals; explicitly set accept_rejected_annotations before training")
    return datasets_from_manifest(chunk["manifest"], context_frames=1,
                                  splits=("train", "val", "test") if include_test else ("train", "val"),
                                  **config.get("dataset_runtime", {}))


def check_splits(datasets):
    owners = {}
    for splits in datasets:
        for split, data in splits.items():
            for group in data.group_ids:
                if group in owners and owners[group] != split:
                    raise ValueError(f"Cross-chunk source-composition leakage: {group}")
                owners[group] = split


def train_stage(config, chunk, name, data, anchor, monitor, *, batch_size, parent=None, pilot=False, trial=0):
    seed_all(config["seed"])
    model = getattr(models, name)()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    directory = external_path(config["root"]) / ("pilot" if pilot else "runs") / name / chunk["id"]
    if pilot:
        directory = directory / f"batch_{batch_size}_trial_{trial}"
    epochs = 1 if pilot else config["epochs"]
    batches = math.ceil(len(data["train"]) / batch_size)
    monitor.update(model=name, chunk=chunk["id"], total=batches * epochs, completed=0, unit="steps")
    def batch(epoch, index, step, loss):
        require_space(config["root"], reserve_gib=config.get("reserve_gib", 100))
        gpu = torch.cuda.memory_allocated() if config["device"] == "cuda" else 0
        monitor.update(epoch=epoch + 1, batch=index + 1, completed=epoch * batches + index + 1,
                       phase="training", loss=loss, global_step=step, gpu_memory_bytes=gpu, last_success=f"optimizer step {step}")
    def checkpoint(path, step):
        monitor.update(last_checkpoint_at=time.time(), checkpoint=path)
        monitor.event("checkpoint", path=path, step=step)
    from training_artifacts import EpochArtifacts, fixed_validation_samples
    artifact_root = external_path(config["root"]) / "artifacts" / (f"pilot_{trial}" if pilot else "training") / chunk["id"]
    sample_path = config.get("artifact_examples")
    samples = fixed_validation_samples(data["val"], sample_path) if sample_path and not pilot else ()
    saved_history = torch.load(directory / "last_checkpoint.pt", weights_only=True)["history"] if (directory / "last_checkpoint.pt").exists() else []
    artifacts = EpochArtifacts(artifact_root / name, model, f"{name} | {'short pilot' if pilot else chunk['id']}",
        samples=samples, history=saved_history,
        cohort=dict(chunk=chunk["id"], manifest=file_identity(chunk["manifest"]) if chunk.get("manifest") else None, seed=42, batch_size=batch_size,
                    epochs=epochs, pilot=pilot, trial=trial))
    if samples and not (directory / "last_checkpoint.pt").exists():
        artifacts.activations(0)
    def epoch(item):
        monitor.update(validation=item["validation"], anchor_validation=item.get("anchor_validation"))
        monitor.event("epoch", **item)
        atomic_json_save({"history": torch.load(directory / "last_checkpoint.pt", weights_only=True)["history"]}, directory / "history.json")
        artifacts(item)
    began = time.monotonic()
    def validation_progress(done, total):
        monitor.update(phase="validation", validation_completed=done, validation_total=total)
    options = dict(num_epochs=epochs,
        checkpoint_dir=directory, batch_size=batch_size, device=config["device"], seed=42,
        silence_weight=0.1, checkpoint_every_steps=1000, checkpoint_every_seconds=300,
        should_stop=monitor.stopping, on_batch=batch, on_checkpoint=checkpoint, on_epoch=epoch,
        anchor_dataset=None if pilot else anchor, stage_from=parent, previous_epochs=config["epochs"] if parent else None,
        on_validation=validation_progress)
    if pilot and not (directory / "last_checkpoint.pt").exists():
        # Exercise an actual saved-step stop/resume with pilot-only weights.
        probe = dict(options, should_stop=lambda: True)
        train_model(model, optimizer, data["train"], data["val"], **probe)
        monitor.event("pilot_saved_step_stop_resume")
    history = train_model(model, optimizer, data["train"], data["val"], **options)
    if len(history) != epochs:
        raise InterruptedError("Stage stopped; checkpoint saved")
    monitor.update(completed=batches * epochs, total=batches * epochs,
                   validation=history[-1]["validation"], phase="validation")
    return directory / "last_checkpoint.pt", time.monotonic() - began


def pilot(config, monitor):
    chunk = config["chunks"][0]
    datasets = chunk_datasets(chunk, config)
    data = {"train": PilotDataset(datasets["train"], 16, 32768), "val": PilotDataset(datasets["val"], 8, 8192)}
    batch_size, trial = 256, time.time_ns()
    reports = []
    while True:
        try:
            monitor.update(total=4, completed=0)
            for name in MODEL_ORDER:
                with Monitor(monitor.directory / f"{trial}_{batch_size}_{name}", "pilot", model=name) as child, stage_logs(child.directory):
                    own_stop = child.stopping
                    child.stopping = lambda: own_stop() or monitor.stopping()
                    checkpoint, elapsed = train_stage(config, chunk, name, data, None, child, batch_size=batch_size, pilot=True, trial=trial)
                    # Resume a completed pilot to exercise schema/state restoration without reusing its weights.
                    train_stage(config, chunk, name, data, None, child, batch_size=batch_size, pilot=True, trial=trial)
                    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
                    reports.append({"model": name, "seconds": elapsed, "validation": saved["history"][-1]["validation"], "estimated_five_epochs_seconds":
                                    elapsed * 5 * len(datasets["train"]) / len(data["train"])})
                monitor.update(completed=len(reports), last_success=name)
            break
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            reports = []
            torch.cuda.empty_cache()
            monitor.event("pilot_retry_oom", batch_size=batch_size)
    result = {"batch_size": batch_size, "reports": reports, "manifest": str(chunk["manifest"]),
              "train_signature": datasets["train"].checkpoint_signature,
              "config_digest": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()}
    atomic_json_save(result, Path(config["root"]) / "pilot_results" / f"{trial}.json")
    atomic_json_save(result, Path(config["root"]) / "pilot_result.json")
    monitor.event("pilot_complete", **result)


def queue(config, monitor):
    root = external_path(config["root"])
    result = json.loads((root / "pilot_result.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if result["config_digest"] != digest:
        raise ValueError("Queue config changed since pilot; repeat pilot or review a new experiment")
    datasets = [chunk_datasets(c, config) for c in config["chunks"] if c.get("enabled", True)]
    chunks = [c for c in config["chunks"] if c.get("enabled", True)]
    check_splits(datasets)
    if result["train_signature"] != datasets[0]["train"].checkpoint_signature:
        raise ValueError("First chunk changed since pilot")
    parents, completed = {}, []
    for chunk, data in zip(chunks, datasets):
        for name in MODEL_ORDER:
            if monitor.stopping():
                return
            with Monitor(root / "monitors" / "training" / name / chunk["id"], "training", model=name, chunk=chunk["id"]) as child, stage_logs(child.directory):
                # A queue stop is passed into the stage without killing an unfinished batch.
                local_stop = child.stopping
                child.stopping = lambda: monitor.stopping() or local_stop()
                checkpoint, _ = train_stage(config, chunk, name, data, datasets[0]["val"], child,
                                            batch_size=result["batch_size"], parent=parents.get(name))
            parents[name] = str(checkpoint)
            completed.append({"chunk": chunk["id"], "model": name, "checkpoint": str(checkpoint)})
            atomic_json_save({"config_digest": digest, "complete": False, "stages": completed}, root / "queue_result.json")
            monitor.update(completed=len(completed), total=len(chunks) * 4, last_success=f"{chunk['id']}/{name}")
    atomic_json_save({"config_digest": digest, "complete": True, "stages": completed}, root / "queue_result.json")


def final_evaluate(config, monitor):
    root = external_path(config["root"])
    result = json.loads((root / "queue_result.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if not result.get("complete") or result["config_digest"] != digest:
        raise ValueError("Final Test requires completed queue and unchanged frozen settings")
    batch_size = json.loads((root / "pilot_result.json").read_text())["batch_size"]
    datasets = [chunk_datasets(c, config, include_test=True) for c in config["chunks"] if c.get("enabled", True)]
    check_splits(datasets)
    by_chunk = dict(zip([c["id"] for c in config["chunks"] if c.get("enabled", True)], datasets))
    for stage in result["stages"]:
        saved = torch.load(stage["checkpoint"], weights_only=True, map_location="cpu")
        if (saved["epoch"] != config["epochs"] or saved["next_batch"] != 0 or
                saved["training_config"]["train"] != by_chunk[stage["chunk"]]["train"].checkpoint_signature or
                saved["training_config"]["val"] != by_chunk[stage["chunk"]]["val"].checkpoint_signature):
            raise ValueError("Training data changed since queue completion")
    output = []
    for name in MODEL_ORDER:
        stage = [s for s in result["stages"] if s["model"] == name][-1]
        model = getattr(models, name)().to(config["device"])
        model.load_state_dict(torch.load(stage["checkpoint"], weights_only=True, map_location=config["device"])["model_state_dict"])
        for chunk, data in zip([c for c in config["chunks"] if c.get("enabled", True)], datasets):
            with Monitor(root / "monitors" / "evaluation" / name / chunk["id"], "evaluation", model=name, chunk=chunk["id"]) as child, stage_logs(child.directory):
                def progress(done, total):
                    if monitor.stopping() or child.stopping():
                        raise InterruptedError("Evaluation stopped")
                    child.update(completed=done, total=total)
                metrics = evaluate_model(model, data["test"], GuitarTabLoss().to(config["device"]),
                    batch_size=batch_size, device=config["device"], on_progress=progress)
                output.append({"model": name, "chunk": chunk["id"], "test": metrics})
                atomic_json_save(output, root / "final_test.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "extract", "prepare", "download", "ingest", "pilot", "queue", "evaluate", "stop", "profile", "benchmark", "dev_pilot", "dev_train", "dev_diagnostics", "guitarset_prepare", "dev_error_examples", "dev_lr_trial", "research_prepare", "dev_regularization_trial", "guitarset_evaluate", "dev_architecture_pilot"])
    parser.add_argument("--attempt-id")
    parser.add_argument("--experiment-id")
    parser.add_argument("--config", default="training_config.json")
    parser.add_argument("--chunk")
    parser.add_argument("--monitor-dir")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    root = external_path(config["root"])
    directory = external_path(args.monitor_dir or root / "monitors" / args.command / (args.chunk or "all"))
    if args.command == "stop":
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "stop.request").touch()
        return
    if args.command == "evaluate" and not args.final:
        raise ValueError("Explicit --final confirmation required")
    directory.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    if args.command == 'dev_architecture_pilot':
        from dev_architecture_pilot import dev_architecture_pilot
        from process_monitor import read_json_snapshot
        if (directory/'status.json').exists():
            status = read_json_snapshot(directory/'status.json')
            if status['state'] in ('running', 'waiting') and alive(status['pid']):
                raise ValueError('Architecture pilot queue already running')
        with Monitor(directory, args.command) as monitor, stage_logs(directory):
            dev_architecture_pilot(config, monitor, args.attempt_id)
        return
    if args.command == 'guitarset_evaluate':
        from guitarset_evaluation import guitarset_evaluate
        from process_monitor import alive, read_json_snapshot
        if (directory/'status.json').exists():
            status=read_json_snapshot(directory/'status.json')
            if status['state'] in ('running','waiting') and alive(status['pid']):
                raise ValueError('GuitarSet evaluation already running')
        with Monitor(directory,args.command) as monitor, stage_logs(directory):
            guitarset_evaluate(config,monitor,args.attempt_id)
        return
    if args.command == "research_prepare":
        from research_prepare import research_prepare
        if (directory / 'status.json').exists():
            from process_monitor import alive, read_json_snapshot
            status = read_json_snapshot(directory / 'status.json')
            if status['state'] in ('running', 'waiting') and alive(status['pid']):
                raise ValueError('Research queue is already running')
        with Monitor(directory, args.command) as monitor, stage_logs(directory):
            research_prepare(config, monitor, args.attempt_id)
        return
    if args.command == "dev_regularization_trial" and (directory / 'status.json').exists():
        from process_monitor import alive, read_json_snapshot
        status = read_json_snapshot(directory / 'status.json')
        if status['state'] in ('running', 'waiting') and alive(status['pid']):
            raise ValueError('Regularization queue is already running or waiting')
    if args.command in ("guitarset_prepare", "dev_error_examples", "dev_lr_trial", "dev_regularization_trial"):
        # These monitored jobs acquire their own waiting, explicitly scoped lease.
        with Monitor(directory, args.command) as monitor, stage_logs(directory):
            if args.command == "guitarset_prepare":
                from guitarset_workflow import guitarset_prepare
                guitarset_prepare(config, monitor)
            elif args.command == "dev_error_examples":
                from dev_audio_examples import dev_error_examples
                dev_error_examples(config, monitor, args.attempt_id)
            elif args.command == "dev_lr_trial":
                from dev_lr_trial import dev_lr_trial
                dev_lr_trial(config, monitor, args.experiment_id)
            else:
                from dev_regularization_trial import dev_regularization_trial
                dev_regularization_trial(config, monitor, args.experiment_id)
        return
    with workflow_lease(root, args.command, args.chunk):
        (directory / "stop.request").unlink(missing_ok=True)
        with (directory / "stdout.log").open("a", encoding="utf-8") as out, (directory / "stderr.log").open("a", encoding="utf-8") as err:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    with Monitor(directory, args.command, chunk=args.chunk) as monitor:
                        if args.command == "dev_diagnostics":
                            from dev_diagnostics import dev_diagnostics
                            dev_diagnostics(config, monitor, args.experiment_id, args.attempt_id)
                        elif args.command == "dev_train":
                            from dev_training import dev_train
                            dev_train(config, monitor, args.experiment_id)
                        elif args.command == "dev_pilot":
                            from dev_pilot import dev_pilot
                            dev_pilot(config, monitor)
                        elif args.command == "benchmark":
                            from benchmark_workflow import benchmark_workflow
                            benchmark_workflow(config, monitor)
                        elif args.command == "profile":
                            from profile_workflow import profile_workflow
                            profile_workflow(config, monitor)
                        elif args.command in ("pilot", "queue", "evaluate"):
                            {"pilot": pilot, "queue": queue, "evaluate": final_evaluate}[args.command](config, monitor)
                        else:
                            chunk = next(c for c in config["chunks"] if c["id"] == args.chunk)
                            if args.command == "ingest":
                                monitor.update(total=2, unit="stages")
                                for index, stage in enumerate(("extract", "verify")):
                                    if monitor.stopping():
                                        raise InterruptedError("Ingest stopped")
                                    child_dir = root / "monitors" / stage / args.chunk
                                    with Monitor(child_dir, stage, chunk=args.chunk) as child, stage_logs(child_dir):
                                        child_stop = child.stopping
                                        child.stopping = lambda: child_stop() or monitor.stopping()
                                        if stage == "extract":
                                            extract(chunk["archive"], chunk["extraction_root"], child, config.get("reserve_gib", 100))
                                        else:
                                            verify(chunk["archive"], chunk["extraction_root"], config["jams_root"], child)
                                    monitor.update(completed=index + 1, last_success=stage)
                            elif args.command == "verify":
                                verify(chunk["archive"], chunk["extraction_root"], config["jams_root"], monitor)
                            elif args.command == "extract":
                                extract(chunk["archive"], chunk["extraction_root"], monitor, config.get("reserve_gib", 100))
                            elif args.command == "download":
                                download(chunk["source"], chunk["archive"], monitor, config.get("reserve_gib", 100))
                            else:
                                prepare(chunk["verification"], Path(chunk["manifest"]).parent, monitor,
                                        config.get("group_aliases", {}), config.get("reserve_gib", 100))
                except InterruptedError:
                    pass
                except BaseException:
                    traceback.print_exc()
                    raise
if __name__ == "__main__":
    main()
