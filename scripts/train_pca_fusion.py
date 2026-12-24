"""Train and benchmark PCA acoustic-spatial fusion models."""

import argparse
import math
import random
import time

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from scripts.pca_fusion_dataset import (
    build_dataset,
    M3_DIR,
    PCA_DIR,
    LABELS,
    AUDIT,
    REFERENCE_REPORT,
    EXPECTED_VALID,
    EXPECTED_WINDOWS,
)

from scripts.fit_ipd_pca import sha256_file

from scripts.train_all_pairs import (
    utc_now,
    save_json,
    save_checkpoint,
    format_duration,
    random_subset,
    sequential_subset,
    validate_sample,
)

from src.models.fusion_tcn import (
    MODEL_NAMES,
    build_fusion_model,
)

from src.training.engine import train_one_epoch
from src.training.evaluation import evaluate_model
from src.training.early_stopping import EarlyStopping


ROOT = Path(__file__).resolve().parents[1]


MODEL_SPECS = {
    "m4pca": {
        "name": "M4-PCA",
        "directory": "m4pca_640",
        "fused_dim": 640,
        "parameters": 164739,
    },
    "m4b": {
        "name": "M4-B",
        "directory": "m4b_projection_256",
        "fused_dim": 256,
        "parameters": 222339,
    },
    "m4c": {
        "name": "M4-C",
        "directory": "m4c_gated_128",
        "fused_dim": 128,
        "parameters": 247043,
    },
}


class TimedLoader:
    """Measure synchronous DataLoader waiting time."""

    def __init__(self, loader, name, interval=250):

        self.loader = loader
        self.name = name
        self.interval = interval

        self.loading_seconds = 0.0
        self.batches = 0

    def __len__(self):

        return len(self.loader)

    def __iter__(self):

        self.loading_seconds = 0.0
        self.batches = 0

        started = time.perf_counter()

        t0 = time.perf_counter()
        iterator = iter(self.loader)
        self.loading_seconds += time.perf_counter() - t0

        total = len(self.loader)

        for index in range(1, total + 1):

            t0 = time.perf_counter()
            batch = next(iterator)
            self.loading_seconds += time.perf_counter() - t0

            self.batches += 1

            yield batch

            if index % self.interval == 0 or index == total:

                elapsed = time.perf_counter() - started

                remaining = (
                    elapsed / index
                ) * (total - index)

                loading_pct = (
                    100 * self.loading_seconds / elapsed
                    if elapsed > 0 else 0.0
                )

                print(
                    f"  {self.name}: {index:,}/{total:,} | "
                    f"{100 * index / total:.1f}% | "
                    f"Elapsed: {format_duration(elapsed)} | "
                    f"ETA: {format_duration(remaining)} | "
                    f"Loading: {loading_pct:.1f}%",
                    flush=True,
                )


def set_seed(seed, cpu_threads):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(cpu_threads)


def validate_dataset(dataset, split):

    if dataset.input_features != 640:

        raise RuntimeError(
            f"{split}: expected 640 input dimensions"
        )

    if len(dataset) != EXPECTED_WINDOWS[split]:

        raise RuntimeError(
            f"{split}: unexpected sequence count"
        )

    if dataset.total_valid_frames != EXPECTED_VALID[split]:

        raise RuntimeError(
            f"{split}: unexpected valid-frame count"
        )


def validate_checkpoint(path, model, config, best_epoch, best_ap):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["epoch"] != best_epoch:

        raise RuntimeError("Checkpoint epoch mismatch")

    if checkpoint["dev_metrics"]["overlap_ap"] != best_ap:

        raise RuntimeError("Checkpoint AP mismatch")

    if checkpoint["config"] != config:

        raise RuntimeError("Checkpoint configuration mismatch")

    restored = build_fusion_model(
        config["model_name"],
        projection_dim=config["projection_dim"],
    )

    restored.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    for name, value in model.state_dict().items():

        if not torch.equal(
            value,
            restored.state_dict()[name],
        ):

            raise RuntimeError(
                f"Checkpoint weight mismatch: {name}"
            )

    optimizer = torch.optim.AdamW(
        restored.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    print("Checkpoint reload validation: PASS")


def tracked_weights(model):

    weights = {
        "backbone": model.backbone.input_projection.weight,
    }

    if model.model_name in ("m4b", "m4c"):

        weights["acoustic_projection"] = (
            model.acoustic_projection[0].weight
        )

        weights["spatial_projection"] = (
            model.spatial_projection[0].weight
        )

    if model.model_name == "m4c":

        weights["gate"] = model.gate.weight

    return weights


def validate_updates(model, initial_weights):

    current = tracked_weights(model)

    for name, before in initial_weights.items():

        after = current[name]

        if not torch.isfinite(after).all().item():

            raise RuntimeError(
                f"Non-finite model weights: {name}"
            )

        if torch.equal(before, after.detach()):

            raise RuntimeError(
                f"Optimizer did not update: {name}"
            )

        print(f"Optimizer update: {name}: PASS")


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train M4-PCA, M4-B and M4-C"
    )

    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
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
        default=200,
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=250,
    )

    parser.add_argument(
        "--m3-dir",
        type=Path,
        default=M3_DIR,
    )

    parser.add_argument(
        "--pca-dir",
        type=Path,
        default=PCA_DIR,
    )

    parser.add_argument(
        "--label-dir",
        type=Path,
        default=LABELS,
    )

    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=AUDIT,
    )

    parser.add_argument(
        "--reference-report",
        type=Path,
        default=REFERENCE_REPORT,
    )

    parser.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Verify compressed IPD file SHA256 hashes.",
    )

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

        parser.error("Invalid seed")

    return args


def main():

    args = parse_args()

    spec = MODEL_SPECS[args.model]

    mode = (
        "smoke" if args.smoke
        else "benchmark" if args.benchmark
        else "full"
    )

    epochs = args.epochs if mode == "full" else 1

    output = args.output_dir

    if output is None:

        output = (
            ROOT / "outputs/training"
            / spec["directory"]
            / f"{mode}_seed{args.seed}"
        )

    output = output.resolve()

    # Never overwrite an existing experiment.
    if output.exists():

        raise FileExistsError(
            f"Experiment already exists: {output}"
        )

    set_seed(args.seed, args.cpu_threads)

    print("=" * 65)
    print(f"{spec['name']} PCA FUSION TRAINING")
    print("=" * 65)
    print("Mode:", mode)
    print("Seed:", args.seed)
    print("CPU threads:", args.cpu_threads)
    print("Pyannote directory:", args.m3_dir)
    print("PCA-IPD directory:", args.pca_dir)

    dataset_started = time.perf_counter()

    dataset_kwargs = {
        "m3_dir": args.m3_dir,
        "pca_dir": args.pca_dir,
        "label_dir": args.label_dir,
        "audit_dir": args.audit_dir,
        "reference_report": args.reference_report,
        "verify_hashes": args.verify_hashes,
    }

    print("\nLoading training dataset...", flush=True)

    full_train = build_dataset(
        "train",
        **dataset_kwargs,
    )

    print("Loading development dataset...", flush=True)

    full_dev = build_dataset(
        "development",
        **dataset_kwargs,
    )

    validate_dataset(full_train, "train")
    validate_dataset(full_dev, "development")

    if full_train.pca_hash != full_dev.pca_hash:

        raise RuntimeError("Inconsistent PCA model hashes")

    dataset_seconds = (
        time.perf_counter() - dataset_started
    )

    full_train_batches = math.ceil(
        len(full_train) / args.batch_size
    )

    full_dev_batches = math.ceil(
        len(full_dev) / args.batch_size
    )

    train_ds = full_train
    dev_ds = full_dev

    if mode == "smoke":

        train_ds = random_subset(
            full_train,
            args.smoke_windows,
            args.seed,
        )

        dev_ds = random_subset(
            full_dev,
            args.smoke_windows,
            args.seed + 1,
        )

    elif mode == "benchmark":

        windows = (
            args.benchmark_batches * args.batch_size
        )

        train_ds = random_subset(
            full_train,
            windows,
            args.seed,
        )

        dev_ds = sequential_subset(
            full_dev,
            windows,
        )

    # Dedicated generator gives all architectures
    # the same training-window order for a given seed.
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=0,
    )

    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_fusion_model(
        args.model,
        projection_dim=128,
    ).to("cpu")

    if model.trainable_parameters != spec["parameters"]:

        raise RuntimeError("Parameter count mismatch")

    if model.fused_dim != spec["fused_dim"]:

        raise RuntimeError("Fusion dimension mismatch")

    if model.receptive_field != 125:

        raise RuntimeError("Receptive field mismatch")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    train_meetings = [
        record[0] for record in full_train.recordings
    ]

    dev_meetings = [
        record[0] for record in full_dev.recordings
    ]

    stats_path = (
        args.audit_dir / "m3_pyannote_train_stats.npz"
    )

    config = {
        "model": spec["name"],
        "model_name": args.model,
        "mode": mode,
        "seed": args.seed,
        "input_features": 640,
        "acoustic_dimensions": 128,
        "spatial_dimensions": 512,
        "original_ipd_dimensions": 3584,
        "microphone_pairs": 28,
        "ipd_frequency_bins": 64,
        "projection_dim": 128,
        "fused_dimensions": model.fused_dim,
        "parameters": model.trainable_parameters,
        "receptive_field": model.receptive_field,
        "hidden_channels": 64,
        "kernel_size": 3,
        "dilations": [1, 2, 4, 8, 16],
        "dropout": 0.1,
        "pca_sha256": full_train.pca_hash,
        "pca_reference_report": str(args.reference_report),
        "pca_reference_sha256": sha256_file(
            args.reference_report
        ),
        "pca_whiten": False,
        "pyannote_normalization": str(stats_path),
        "normalization_sha256": sha256_file(stats_path),
        "pca_additional_normalization": False,
        "train_meetings": train_meetings,
        "dev_meetings": dev_meetings,
        "test_meetings_used": False,
        "train_valid_frames": full_train.total_valid_frames,
        "dev_valid_frames": full_dev.total_valid_frames,
        "train_windows": len(full_train),
        "dev_windows": len(full_dev),
        "used_train_windows": len(train_ds),
        "used_dev_windows": len(dev_ds),
        "full_train_batches": full_train_batches,
        "full_dev_batches": full_dev_batches,
        "sequence_length": 200,
        "train_stride": 100,
        "dev_stride": 200,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "max_grad_norm": 1.0,
        "class_weighting": "none",
        "checkpoint_metric": "development_overlap_ap",
        "batch_size": args.batch_size,
        "epochs": epochs,
        "patience": args.patience,
        "device": "cpu",
        "cpu_threads": args.cpu_threads,
        "num_workers": 0,
        "train_shuffle": True,
        "train_shuffle_seed": args.seed,
        "dev_shuffle": False,
        "m3_dir": str(args.m3_dir),
        "pca_dir": str(args.pca_dir),
        "label_dir": str(args.label_dir),
        "audit_dir": str(args.audit_dir),
        "verify_hashes": args.verify_hashes,
        "dataset_initialization_seconds": dataset_seconds,
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "started_at": utc_now(),
    }

    # Reserve output directory without overwriting.
    output.mkdir(parents=True, exist_ok=False)

    save_json(output / "config.json", config)

    print("\nDATASET AND MODEL VALIDATION")
    print("=" * 65)
    print("Training meetings:", len(train_meetings))
    print("Development meetings:", len(dev_meetings))
    print("Training sequences:", f"{len(full_train):,}")
    print("Development sequences:", f"{len(full_dev):,}")
    print("Used training sequences:", f"{len(train_ds):,}")
    print("Used development sequences:", f"{len(dev_ds):,}")
    print("Input dimensions:", 640)
    print("Fused dimensions:", model.fused_dim)
    print("Parameters:", f"{model.trainable_parameters:,}")
    print("Receptive field:", model.receptive_field)
    print("Dataset initialization:", format_duration(dataset_seconds))
    print("Output:", output)

    validate_sample(
        train_ds,
        model,
        640,
    )

    initial_weights = {}

    if mode == "smoke":

        initial_weights = {
            name: value.detach().clone()
            for name, value in tracked_weights(model).items()
        }

    stopping = EarlyStopping(
        patience=args.patience
    )

    history = []

    train_progress = TimedLoader(
        train_loader,
        "Training",
        args.progress_every,
    )

    dev_progress = TimedLoader(
        dev_loader,
        "Development",
        args.progress_every,
    )

    stopped_early = False

    run_started = time.perf_counter()

    for epoch in range(1, epochs + 1):

        print(
            f"\nStarting epoch {epoch}/{epochs}",
            flush=True,
        )

        t0 = time.perf_counter()

        train_result = train_one_epoch(
            model=model,
            dataloader=train_progress,
            optimizer=optimizer,
            device="cpu",
            max_grad_norm=1.0,
            class_weights=None,
        )

        train_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()

        dev_result = evaluate_model(
            model=model,
            dataloader=dev_progress,
            device="cpu",
        )

        dev_seconds = time.perf_counter() - t0

        if mode == "full":

            if dev_result["valid_frames"] != EXPECTED_VALID["development"]:

                raise RuntimeError(
                    "Development valid-frame count mismatch"
                )

        confusion = np.asarray(
            dev_result["confusion_matrix"]
        )

        if int(confusion.sum()) != dev_result["valid_frames"]:

            raise RuntimeError(
                "Confusion matrix count mismatch"
            )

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
            "train_loading_seconds": (
                train_progress.loading_seconds
            ),
            "train_nonloading_seconds": max(
                0.0,
                train_seconds - train_progress.loading_seconds,
            ),
            "dev_seconds": dev_seconds,
            "dev_loading_seconds": (
                dev_progress.loading_seconds
            ),
            "dev_nonloading_seconds": max(
                0.0,
                dev_seconds - dev_progress.loading_seconds,
            ),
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
                    f"Non-finite metric: {key}"
                )

        history.append(record)

        print("\nEPOCH RESULTS")
        print("-" * 65)
        print(f"Training loss:   {record['train_loss']:.6f}")
        print(f"Development loss:{record['dev_loss']:.6f}")
        print(f"Overlap AP:      {record['overlap_ap']:.6f}")
        print(f"Overlap F1:      {record['overlap_f1']:.6f}")
        print(f"Macro F1:        {record['macro_f1']:.6f}")

        print(
            "Training duration:",
            format_duration(train_seconds),
        )

        print(
            "Training data loading:",
            format_duration(train_progress.loading_seconds),
        )

        print(
            "Training non-loading time:",
            format_duration(record["train_nonloading_seconds"]),
        )

        print(
            "Development duration:",
            format_duration(dev_seconds),
        )

        print(
            "Epoch duration:",
            format_duration(record["epoch_seconds"]),
        )

        if mode == "benchmark":

            train_per_batch = (
                train_seconds / len(train_loader)
            )

            dev_per_batch = (
                dev_seconds / len(dev_loader)
            )

            estimated_train = (
                train_per_batch * full_train_batches
            )

            estimated_dev = (
                dev_per_batch * full_dev_batches
            )

            estimated_epoch = (
                estimated_train + estimated_dev
            )

            benchmark = {
                "model": spec["name"],
                "seed": args.seed,
                "parameters": model.trainable_parameters,
                "dataset_initialization_seconds": dataset_seconds,
                "train_batches": len(train_loader),
                "dev_batches": len(dev_loader),
                "train_seconds": train_seconds,
                "dev_seconds": dev_seconds,
                "train_loading_seconds": (
                    train_progress.loading_seconds
                ),
                "train_nonloading_seconds": (
                    record["train_nonloading_seconds"]
                ),
                "dev_loading_seconds": (
                    dev_progress.loading_seconds
                ),
                "dev_nonloading_seconds": (
                    record["dev_nonloading_seconds"]
                ),
                "train_loading_percent": (
                    100 * train_progress.loading_seconds
                    / train_seconds
                ),
                "train_seconds_per_batch": train_per_batch,
                "dev_seconds_per_batch": dev_per_batch,
                "full_train_batches": full_train_batches,
                "full_dev_batches": full_dev_batches,
                "estimated_train_seconds": estimated_train,
                "estimated_dev_seconds": estimated_dev,
                "estimated_epoch_seconds": estimated_epoch,
                "estimated_epoch_hours": estimated_epoch / 3600,
                "estimated_20_epoch_hours": (
                    estimated_epoch * 20 / 3600
                ),
                "note": (
                    "Approximation only. SSD caching, CPU "
                    "temperature and pooled AP calculations "
                    "may affect complete epoch runtime."
                ),
            }

            save_json(output / "history.json", history)

            save_json(
                output / "benchmark.json",
                benchmark,
            )

            print("\nRUNTIME BENCHMARK")
            print("=" * 65)

            print(
                f"Training data loading: "
                f"{benchmark['train_loading_percent']:.2f}%"
            )

            print(
                "Estimated full training pass:",
                format_duration(estimated_train),
            )

            print(
                "Estimated full development pass:",
                format_duration(estimated_dev),
            )

            print(
                "Estimated full epoch:",
                format_duration(estimated_epoch),
            )

            print(
                f"Estimated 20 epochs: "
                f"{benchmark['estimated_20_epoch_hours']:.2f} hours"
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

            print("New best checkpoint saved")

        save_json(
            output / "history.json",
            history,
        )

        if should_stop:

            stopped_early = True

            print(f"Early stopping at epoch {epoch}")

            break

    if mode == "smoke":

        validate_updates(
            model,
            initial_weights,
        )

        validate_checkpoint(
            output / "best_model.pt",
            model,
            config,
            stopping.best_epoch,
            stopping.best_score,
        )

    best_record = next(
        record for record in history
        if record["epoch"] == stopping.best_epoch
    )

    elapsed = time.perf_counter() - run_started

    summary = {
        "model": spec["name"],
        "model_name": args.model,
        "seed": args.seed,
        "mode": mode,
        "parameters": model.trainable_parameters,
        "epochs_completed": len(history),
        "best_epoch": stopping.best_epoch,
        "best_overlap_ap": stopping.best_score,
        "best_overlap_f1": best_record["overlap_f1"],
        "best_macro_f1": best_record["macro_f1"],
        "early_stopped": stopped_early,
        "dataset_initialization_seconds": dataset_seconds,
        "total_seconds": elapsed,
        "total_hours": elapsed / 3600,
        "checkpoint": str(output / "best_model.pt"),
        "completed_at": utc_now(),
    }

    save_json(
        output / "summary.json",
        summary,
    )

    print("\n" + "=" * 65)

    if mode == "smoke":

        print(f"{spec['name']} SMOKE TEST PASSED")

    else:

        print(f"{spec['name']} TRAINING COMPLETED")

    print("=" * 65)
    print("Best epoch:", stopping.best_epoch)
    print("Best overlap AP:", stopping.best_score)
    print("Best overlap F1:", best_record["overlap_f1"])
    print("Best macro F1:", best_record["macro_f1"])
    print("Total duration:", format_duration(elapsed))
    print("Results:", output)


if __name__ == "__main__":

    main()
