"""Train M2-A and M4-A using all 28 microphone-pair IPD features."""

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts.all_pairs_dataset import (
    AllPairsDataset,
    read_official_splits,
    validate_normalization,
    M2_DIR,
    M3_DIR,
    IPD_DIR,
    LABELS,
    AUDIT,
)

from src.models.tcn import SpeechTCN
from src.training.engine import train_one_epoch
from src.training.evaluation import evaluate_model
from src.training.early_stopping import EarlyStopping


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TRAIN_WINDOWS = 126_727
EXPECTED_DEV_WINDOWS = 9_951

EXPECTED_TRAIN_VALID = 12_147_428
EXPECTED_DEV_VALID = 1_920_947

MODEL_SPECS = {
    "m2a": {
        "name": "M2-A",
        "acoustic": "logmel",
        "input_features": 3664,
        "features": "80_logmel_3584_ipd_28pairs_64bins",
        "stats": "m1_logmel_train_stats.npz",
        "output": "m2a_all_pairs_3664",
    },
    "m4a": {
        "name": "M4-A",
        "acoustic": "pyannote",
        "input_features": 3712,
        "features": "128_pyannote_3584_ipd_28pairs_64bins",
        "stats": "m3_pyannote_train_stats.npz",
        "output": "m4a_all_pairs_3712",
    },
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):
    """Write JSON atomically to protect completed results."""

    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    temporary.replace(path)


def save_checkpoint(path, checkpoint):
    """Replace checkpoint only after a successful complete write."""

    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")

    torch.save(checkpoint, temporary)
    temporary.replace(path)


def format_duration(seconds):

    seconds = int(seconds)

    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class ProgressLoader:
    """Report progress without changing the existing training engine."""

    def __init__(self, loader, name, interval=250):

        self.loader = loader
        self.name = name
        self.interval = interval

    def __len__(self):
        return len(self.loader)

    def __iter__(self):

        started = time.perf_counter()
        total = len(self.loader)

        for index, batch in enumerate(self.loader, start=1):

            yield batch

            if index % self.interval == 0 or index == total:

                elapsed = time.perf_counter() - started
                seconds_per_batch = elapsed / index

                remaining = seconds_per_batch * (total - index)

                print(
                    f"  {self.name}: {index:,}/{total:,} batches | "
                    f"{100 * index / total:.1f}% | "
                    f"Elapsed: {format_duration(elapsed)} | "
                    f"ETA: {format_duration(remaining)}",
                    flush=True,
                )


def random_subset(dataset, count, seed):
    """Sample windows throughout the dataset without replacement."""

    count = min(count, len(dataset))

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        len(dataset),
        size=count,
        replace=False,
    )

    return Subset(dataset, indices.tolist())


def sequential_subset(dataset, count, blocks=12):
    """Sample contiguous blocks across the development dataset."""

    count = min(count, len(dataset))

    blocks = min(blocks, count)

    boundaries = np.linspace(
        0,
        len(dataset),
        blocks + 1,
        dtype=np.int64,
    )

    base, extra = divmod(count, blocks)

    indices = []

    for i in range(blocks):

        length = base + int(i < extra)

        left = int(boundaries[i])
        right = int(boundaries[i + 1])

        start = left + max(0, (right - left - length) // 2)

        indices.extend(range(start, start + length))

    if len(indices) != count or len(set(indices)) != count:
        raise RuntimeError("Invalid benchmark subset")

    return Subset(dataset, indices)


def validate_dataset(dataset, expected_windows, expected_valid,
                     expected_dim):

    if len(dataset) != expected_windows:
        raise RuntimeError(
            f"Expected {expected_windows:,} windows, "
            f"found {len(dataset):,}"
        )

    if dataset.input_features != expected_dim:
        raise RuntimeError("Unexpected input dimensions")

    valid_frames = sum(
        int(np.count_nonzero(mask))
        for _, _, _, _, mask in dataset.recordings
    )

    if valid_frames != expected_valid:
        raise RuntimeError(
            f"Expected {expected_valid:,} valid frames, "
            f"found {valid_frames:,}"
        )

    return valid_frames


def validate_sample(dataset, model, input_features):
    """Check one sample and the model's frame-level output."""

    sample = dataset[0]

    x = sample["features"]
    y = sample["labels"]
    mask = sample["valid_mask"]

    if tuple(x.shape) != (200, input_features):
        raise RuntimeError("Unexpected feature shape")

    if tuple(y.shape) != (200,):
        raise RuntimeError("Unexpected label shape")

    if tuple(mask.shape) != (200,):
        raise RuntimeError("Unexpected mask shape")

    if x.dtype != torch.float32:
        raise RuntimeError("Features must be float32")

    if y.dtype != torch.int64 or mask.dtype != torch.bool:
        raise RuntimeError("Invalid label or mask dtype")

    if not torch.isfinite(x).all().item():
        raise RuntimeError("Non-finite input features")

    model.eval()

    with torch.no_grad():
        logits = model(x.unsqueeze(0))

    if tuple(logits.shape) != (1, 200, 3):
        raise RuntimeError("Unexpected model output shape")

    if not torch.isfinite(logits).all().item():
        raise RuntimeError("Non-finite model output")

    print("Sample feature shape:", tuple(x.shape), flush=True)
    print("Model output shape:", tuple(logits.shape), flush=True)
    print("Forward-pass validation: PASS", flush=True)


def validate_checkpoint(path, input_features, model, best_epoch,
                        best_ap):
    """Reload a smoke checkpoint and verify saved model parameters."""

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["epoch"] != best_epoch:
        raise RuntimeError("Incorrect checkpoint epoch")

    if checkpoint["dev_metrics"]["overlap_ap"] != best_ap:
        raise RuntimeError("Incorrect checkpoint development AP")

    restored_model = SpeechTCN(
        input_features=input_features
    )

    restored_model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    restored_state = restored_model.state_dict()

    for name, parameter in model.state_dict().items():

        if not torch.equal(parameter, restored_state[name]):
            raise RuntimeError(
                f"Checkpoint verification failed: {name}"
            )

    restored_optimizer = torch.optim.AdamW(
        restored_model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    restored_optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    print("Checkpoint reload validation: PASS", flush=True)


def main():

    parser = argparse.ArgumentParser(
        description="Train M2-A and M4-A all-pair IPD models"
    )

    parser.add_argument(
        "--model",
        choices=["m2a", "m4a"],
        required=True,
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--cpu-threads", type=int, default=4)

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--smoke",
        "--smoke-test",
        dest="smoke",
        action="store_true",
    )

    modes.add_argument(
        "--benchmark",
        action="store_true",
    )

    parser.add_argument(
        "--smoke-windows",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--benchmark-batches",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=250,
    )

    parser.add_argument("--m2-dir", type=Path, default=M2_DIR)
    parser.add_argument("--m3-dir", type=Path, default=M3_DIR)
    parser.add_argument("--ipd-dir", type=Path, default=IPD_DIR)
    parser.add_argument("--label-dir", type=Path, default=LABELS)
    parser.add_argument("--audit-dir", type=Path, default=AUDIT)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    if min(
        args.epochs,
        args.batch_size,
        args.patience,
        args.cpu_threads,
        args.smoke_windows,
        args.benchmark_batches,
        args.progress_every,
    ) < 1:
        parser.error("Training settings must be positive")

    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be between 0 and 2**32 - 1")

    spec = MODEL_SPECS[args.model]
    input_features = spec["input_features"]

    if args.smoke:
        mode = "smoke"
    elif args.benchmark:
        mode = "benchmark"
    else:
        mode = "full"

    epochs = 1 if mode != "full" else args.epochs

    if args.output_dir is None:

        output = (
            ROOT / "outputs/training"
            / spec["output"]
            / f"{mode}_seed{args.seed}"
        )

    else:
        output = args.output_dir.resolve()

    # Reject an existing directory, including incomplete runs.
    if output.exists():
        raise FileExistsError(
            f"Experiment output already exists: {output}"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    torch.set_num_threads(args.cpu_threads)

    splits = read_official_splits(args.audit_dir)

    validate_normalization(
        spec["acoustic"],
        audit_dir=args.audit_dir,
    )

    print("Loading official datasets...", flush=True)

    dataset_kwargs = {
        "acoustic": spec["acoustic"],
        "m2_dir": args.m2_dir,
        "m3_dir": args.m3_dir,
        "ipd_dir": args.ipd_dir,
        "label_dir": args.label_dir,
        "audit_dir": args.audit_dir,
    }

    train_ds = AllPairsDataset(
        splits["train"],
        stride=100,
        **dataset_kwargs,
    )

    dev_ds = AllPairsDataset(
        splits["development"],
        stride=200,
        **dataset_kwargs,
    )

    train_valid = validate_dataset(
        train_ds,
        EXPECTED_TRAIN_WINDOWS,
        EXPECTED_TRAIN_VALID,
        input_features,
    )

    dev_valid = validate_dataset(
        dev_ds,
        EXPECTED_DEV_WINDOWS,
        EXPECTED_DEV_VALID,
        input_features,
    )

    full_train_windows = len(train_ds)
    full_dev_windows = len(dev_ds)

    full_train_batches = math.ceil(
        full_train_windows / args.batch_size
    )

    full_dev_batches = math.ceil(
        full_dev_windows / args.batch_size
    )

    if args.smoke:

        train_ds = random_subset(
            train_ds,
            args.smoke_windows,
            args.seed,
        )

        dev_ds = random_subset(
            dev_ds,
            args.smoke_windows,
            args.seed + 1,
        )

    elif args.benchmark:

        windows = (
            args.benchmark_batches * args.batch_size
        )

        train_ds = random_subset(
            train_ds,
            windows,
            args.seed,
        )

        dev_ds = sequential_subset(
            dev_ds,
            windows,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = SpeechTCN(
        input_features=input_features
    ).to("cpu")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    stats_path = args.audit_dir / spec["stats"]

    config = {
        "model": "SpeechTCN",
        "experiment": spec["name"],
        "mode": mode,
        "features": spec["features"],
        "input_features": input_features,
        "parameters": parameters,
        "microphone_pairs": 28,
        "ipd_frequency_bins": 64,
        "ipd_dimensions": 3584,
        "train_meetings": splits["train"],
        "dev_meetings": splits["development"],
        "test_meetings_used": False,
        "normalization_stats": str(stats_path),
        "normalization_train_frames": train_valid,
        "ipd_normalization": "none_as_in_m2",
        "train_valid_frames": train_valid,
        "dev_valid_frames": dev_valid,
        "train_windows": full_train_windows,
        "dev_windows": full_dev_windows,
        "used_train_windows": len(train_ds),
        "used_dev_windows": len(dev_ds),
        "full_train_batches": full_train_batches,
        "full_dev_batches": full_dev_batches,
        "sequence_length": 200,
        "train_stride": 100,
        "dev_stride": 200,
        "hidden_channels": 64,
        "kernel_size": 3,
        "dilations": [1, 2, 4, 8, 16],
        "dropout": 0.1,
        "receptive_field": model.receptive_field,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "max_grad_norm": 1.0,
        "batch_size": args.batch_size,
        "epochs": epochs,
        "patience": args.patience,
        "class_weighting": "none",
        "checkpoint_metric": "pooled_development_overlap_ap",
        "seed": args.seed,
        "device": "cpu",
        "cpu_threads": args.cpu_threads,
        "num_workers": 0,
        "torch_version": str(torch.__version__),
        "smoke_test": args.smoke,
        "benchmark": args.benchmark,
        "m2_dir": str(args.m2_dir),
        "m3_dir": str(args.m3_dir),
        "ipd_dir": str(args.ipd_dir),
        "label_dir": str(args.label_dir),
        "audit_dir": str(args.audit_dir),
        "started_at": utc_now(),
    }

    # Atomic directory reservation prevents overlapping runs
    # from writing into the same experiment directory.
    output.mkdir(parents=True, exist_ok=False)

    save_json(output / "config.json", config)

    print("\n" + "=" * 65, flush=True)
    print(f"{spec['name']} ALL-PAIR IPD TRAINING", flush=True)
    print("=" * 65, flush=True)

    print("Mode:", mode, flush=True)
    print("Seed:", args.seed, flush=True)
    print("Device: CPU", flush=True)
    print("CPU threads:", args.cpu_threads, flush=True)
    print("Input dimensions:", input_features, flush=True)
    print("Trainable parameters:", f"{parameters:,}", flush=True)
    print("Receptive field:", model.receptive_field, flush=True)
    print("Training meetings:", len(splits["train"]), flush=True)
    print("Development meetings:", len(splits["development"]),
          flush=True)
    print("Full training sequences:", f"{full_train_windows:,}",
          flush=True)
    print("Full development sequences:", f"{full_dev_windows:,}",
          flush=True)
    print("Used training sequences:", f"{len(train_ds):,}",
          flush=True)
    print("Used development sequences:", f"{len(dev_ds):,}",
          flush=True)
    print("Maximum epochs:", epochs, flush=True)
    print("Output:", output, flush=True)

    initial_projection = None

    if args.smoke:

        validate_sample(
            train_ds,
            model,
            input_features,
        )

        initial_projection = (
            model.input_projection.weight.detach().clone()
        )

    stopping = EarlyStopping(
        patience=args.patience
    )

    history = []

    train_progress = ProgressLoader(
        train_loader,
        "Training",
        args.progress_every,
    )

    dev_progress = ProgressLoader(
        dev_loader,
        "Development",
        args.progress_every,
    )

    run_started = time.perf_counter()
    stopped_early = False

    for epoch in range(1, epochs + 1):

        print(
            f"\nStarting epoch {epoch}/{epochs}",
            flush=True,
        )

        train_started = time.perf_counter()

        train_result = train_one_epoch(
            model=model,
            dataloader=train_progress,
            optimizer=optimizer,
            device="cpu",
            max_grad_norm=1.0,
            class_weights=None,
        )

        train_seconds = (
            time.perf_counter() - train_started
        )

        dev_started = time.perf_counter()

        dev_result = evaluate_model(
            model=model,
            dataloader=dev_progress,
            device="cpu",
        )

        dev_seconds = (
            time.perf_counter() - dev_started
        )

        if mode == "full":

            if dev_result["valid_frames"] != EXPECTED_DEV_VALID:
                raise RuntimeError(
                    "Development valid-frame count mismatch"
                )

        confusion = np.asarray(
            dev_result["confusion_matrix"]
        )

        if int(confusion.sum()) != dev_result["valid_frames"]:
            raise RuntimeError("Confusion matrix count mismatch")

        record = {
            "epoch": epoch,
            "train_loss": float(train_result["loss"]),
            "dev_loss": float(dev_result["loss"]),
            "train_valid_frame_occurrences": int(
                train_result["valid_frame_occurrences"]
            ),
            "train_batches_processed": int(
                train_result["batches"]
            ),
            "dev_valid_frames": int(
                dev_result["valid_frames"]
            ),
            "overlap_ap": float(dev_result["overlap_ap"]),
            "overlap_f1": float(dev_result["overlap_f1"]),
            "overlap_precision": float(
                dev_result["overlap_precision"]
            ),
            "overlap_recall": float(
                dev_result["overlap_recall"]
            ),
            "macro_f1": float(dev_result["macro_f1"]),
            "confusion_matrix": confusion.tolist(),
            "train_seconds": train_seconds,
            "dev_seconds": dev_seconds,
            "epoch_seconds": train_seconds + dev_seconds,
        }

        for key in (
            "train_loss",
            "dev_loss",
            "overlap_ap",
            "overlap_f1",
            "overlap_precision",
            "overlap_recall",
            "macro_f1",
        ):

            if not math.isfinite(record[key]):
                raise RuntimeError(
                    f"Invalid metric: {key}"
                )

        history.append(record)

        print(
            f"\nEpoch {epoch:02d}/{epochs:02d} | "
            f"Train loss: {record['train_loss']:.4f} | "
            f"Dev loss: {record['dev_loss']:.4f} | "
            f"Overlap AP: {record['overlap_ap']:.4f} | "
            f"Overlap F1: {record['overlap_f1']:.4f} | "
            f"Macro-F1: {record['macro_f1']:.4f}",
            flush=True,
        )

        print(
            "Epoch duration:",
            format_duration(record["epoch_seconds"]),
            flush=True,
        )

        if args.benchmark:

            train_seconds_per_batch = (
                train_seconds / len(train_loader)
            )

            dev_seconds_per_batch = (
                dev_seconds / len(dev_loader)
            )

            estimated_train_seconds = (
                train_seconds_per_batch * full_train_batches
            )

            estimated_dev_seconds = (
                dev_seconds_per_batch * full_dev_batches
            )

            estimated_epoch_seconds = (
                estimated_train_seconds
                + estimated_dev_seconds
            )

            benchmark = {
                "model": spec["name"],
                "seed": args.seed,
                "train_batches": len(train_loader),
                "dev_batches": len(dev_loader),
                "train_seconds": train_seconds,
                "dev_seconds": dev_seconds,
                "train_seconds_per_batch":
                    train_seconds_per_batch,
                "dev_seconds_per_batch":
                    dev_seconds_per_batch,
                "full_train_batches": full_train_batches,
                "full_dev_batches": full_dev_batches,
                "estimated_train_seconds":
                    estimated_train_seconds,
                "estimated_dev_seconds":
                    estimated_dev_seconds,
                "estimated_epoch_seconds":
                    estimated_epoch_seconds,
                "estimated_epoch_hours":
                    estimated_epoch_seconds / 3600,
                "estimated_20_epoch_hours":
                    estimated_epoch_seconds * 20 / 3600,
                "estimated_3_seed_20_epoch_hours":
                    estimated_epoch_seconds * 60 / 3600,
                "note": (
                    "Approximation only. Disk caching, "
                    "thermal throttling and pooled AP "
                    "calculation can affect runtime."
                ),
            }

            save_json(output / "history.json", history)

            save_json(
                output / "benchmark.json",
                benchmark,
            )

            print("\n" + "=" * 65, flush=True)
            print("RUNTIME BENCHMARK", flush=True)
            print("=" * 65, flush=True)

            print(
                f"Training seconds/batch: "
                f"{train_seconds_per_batch:.4f}"
            )

            print(
                f"Development seconds/batch: "
                f"{dev_seconds_per_batch:.4f}"
            )

            print(
                "Estimated full training pass:",
                format_duration(estimated_train_seconds),
            )

            print(
                "Estimated full development pass:",
                format_duration(estimated_dev_seconds),
            )

            print(
                "Estimated full epoch:",
                format_duration(estimated_epoch_seconds),
            )

            print(
                f"Estimated 20 epochs: "
                f"{benchmark['estimated_20_epoch_hours']:.2f} hours"
            )

            print(
                f"Estimated 3 seeds x 20 epochs: "
                f"{benchmark['estimated_3_seed_20_epoch_hours']:.2f} hours"
            )

            print("No model checkpoint saved.")
            print("BENCHMARK COMPLETED")

            return

        improved, should_stop = stopping.update(
            record["overlap_ap"],
            epoch,
        )

        if improved:

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "dev_metrics": record,
            }

            save_checkpoint(
                output / "best_model.pt",
                checkpoint,
            )

            print("New best checkpoint saved", flush=True)

        save_json(output / "history.json", history)

        if should_stop:

            stopped_early = True

            print(
                f"Early stopping at epoch {epoch}",
                flush=True,
            )

            break

    if args.smoke:

        if torch.equal(
            initial_projection,
            model.input_projection.weight.detach(),
        ):
            raise RuntimeError(
                "Smoke test failed: model weights did not change"
            )

        print("Optimizer update validation: PASS", flush=True)

        validate_checkpoint(
            output / "best_model.pt",
            input_features,
            model,
            stopping.best_epoch,
            stopping.best_score,
        )

        overlap_reference_frames = int(
            history[-1]["confusion_matrix"][2][0]
            + history[-1]["confusion_matrix"][2][1]
            + history[-1]["confusion_matrix"][2][2]
        )

        print(
            "Smoke development overlap frames:",
            overlap_reference_frames,
        )

        if overlap_reference_frames == 0:
            print(
                "WARNING: smoke subset contains no reference "
                "overlap frames. Its AP is not informative."
            )

    elapsed = time.perf_counter() - run_started

    summary = {
        "model": spec["name"],
        "seed": args.seed,
        "mode": mode,
        "completed_at": utc_now(),
        "smoke_test": args.smoke,
        "epochs_completed": len(history),
        "best_epoch": stopping.best_epoch,
        "best_overlap_ap": stopping.best_score,
        "early_stopped": stopped_early,
        "total_seconds": elapsed,
        "total_hours": elapsed / 3600,
        "checkpoint": str(output / "best_model.pt"),
    }

    save_json(output / "summary.json", summary)

    print("\n" + "=" * 65, flush=True)

    if args.smoke:
        print(f"{spec['name']} SMOKE TEST PASSED")
    else:
        print(f"{spec['name']} TRAINING COMPLETED")

    print("=" * 65)
    print("Best epoch:", stopping.best_epoch)
    print("Best development AP:", stopping.best_score)
    print("Total duration:", format_duration(elapsed))
    print("Results:", output)


if __name__ == "__main__":
    main()
