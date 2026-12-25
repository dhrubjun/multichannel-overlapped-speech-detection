"""Train and benchmark M2-PCA, M2-B and M2-C."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from scripts.m2_pca_dataset import (
    build_dataset,
    ROOT,
    AUDIT,
    LABELS,
    LOGMEL_DIR,
    PCA_DIR,
    REFERENCE_REPORT,
    LOGMEL_AUDIT,
    INPUT_DIM,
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

from scripts.train_pca_fusion import (
    TimedLoader,
    set_seed,
)

from src.models.m2_fusion_tcn import (
    MODEL_NAMES,
    MODEL_SPECS,
    build_m2_model,
    tracked_m2_weights,
)
from src.training.engine import train_one_epoch
from src.training.evaluation import evaluate_model
from src.training.early_stopping import EarlyStopping


def validate_m2_updates(model, initial_weights):

    current = tracked_m2_weights(model)

    for name, before in initial_weights.items():

        after = current[name]

        if not torch.isfinite(after).all().item():

            raise RuntimeError(
                f"Nonfinite weights: {name}"
            )

        if torch.equal(before, after.detach()):

            raise RuntimeError(
                f"Optimizer failed to update: {name}"
            )

        print(f"Optimizer update: {name}: PASS")


def validate_m2_checkpoint(
    path,
    model,
    config,
    best_epoch,
    best_ap,
):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["epoch"] != best_epoch:

        raise RuntimeError(
            "Checkpoint epoch mismatch"
        )

    if checkpoint["dev_metrics"]["overlap_ap"] != best_ap:

        raise RuntimeError(
            "Checkpoint AP mismatch"
        )

    if checkpoint["config"] != config:

        raise RuntimeError(
            "Checkpoint configuration mismatch"
        )

    restored = build_m2_model(
        config["model_name"]
    )

    restored.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    restored_state = restored.state_dict()

    for name, value in model.state_dict().items():

        if not torch.equal(
            value,
            restored_state[name],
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


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train M2-PCA, M2-B and M2-C"
    )

    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default="m2pca",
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
        "--logmel-dir",
        type=Path,
        default=LOGMEL_DIR,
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
        "--logmel-audit",
        type=Path,
        default=LOGMEL_AUDIT,
    )

    parser.add_argument(
        "--verify-hashes",
        action="store_true",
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

        parser.error("Invalid random seed")

    return args


def main():

    args = parse_args()

    spec = MODEL_SPECS[args.model]

    mode = (
        "smoke" if args.smoke
        else "benchmark" if args.benchmark
        else "full"
    )

    epochs = (
        args.epochs if mode == "full" else 1
    )

    output = args.output_dir

    if output is None:

        output = (
            ROOT / "outputs/training" / spec["directory"]
            / f"{mode}_seed{args.seed}"
        )

    output = output.resolve()

    if output.exists():

        raise FileExistsError(
            f"Experiment already exists: {output}"
        )

    set_seed(
        args.seed,
        args.cpu_threads,
    )

    print("=" * 65)
    print(f"{spec['name']} TRAINING")
    print("=" * 65)
    print("Mode:", mode)
    print("Seed:", args.seed)
    print("Log-Mel directory:", args.logmel_dir)
    print("PCA directory:", args.pca_dir)

    started = time.perf_counter()

    kwargs = {
        "logmel_dir": args.logmel_dir,
        "pca_dir": args.pca_dir,
        "label_dir": args.label_dir,
        "audit_dir": args.audit_dir,
        "reference_report": args.reference_report,
        "logmel_audit": args.logmel_audit,
        "verify_hashes": args.verify_hashes,
    }

    print(
        "\nLoading training dataset...",
        flush=True,
    )

    full_train = build_dataset(
        "train",
        **kwargs,
    )

    print(
        "Loading development dataset...",
        flush=True,
    )

    full_dev = build_dataset(
        "development",
        **kwargs,
    )

    for dataset, split in (
        (full_train, "train"),
        (full_dev, "development"),
    ):

        if (
            dataset.input_features != INPUT_DIM
            or len(dataset) != EXPECTED_WINDOWS[split]
            or dataset.total_valid_frames
            != EXPECTED_VALID[split]
        ):

            raise RuntimeError(
                f"{split}: dataset validation failed"
            )

    if full_train.pca_hash != full_dev.pca_hash:

        raise RuntimeError("PCA provenance mismatch")

    dataset_seconds = (
        time.perf_counter() - started
    )

    train_ds = full_train
    dev_ds = full_dev

    if args.smoke:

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

    elif args.benchmark:

        windows = (
            args.benchmark_batches
            * args.batch_size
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

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    full_train_batches = math.ceil(
        len(full_train) / args.batch_size
    )

    full_dev_batches = math.ceil(
        len(full_dev) / args.batch_size
    )

    model = build_m2_model(
        args.model
    ).to("cpu")

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    if parameters != spec["parameters"]:

        raise RuntimeError(
            f"Incorrect model parameter count: {parameters}"
        )

    if model.receptive_field != 125:

        raise RuntimeError(
            "Incorrect receptive field"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    stats_path = (
        args.audit_dir
        / "m1_logmel_train_stats.npz"
    )

    config = {
        "model": spec["name"],
        "model_name": args.model,
        "architecture": (
            "SpeechTCN"
            if args.model == "m2pca"
            else "M2FusionTCN"
        ),
        "projection_dim": (
            None if args.model == "m2pca" else 128
        ),
        "fused_dimensions": spec["fused_dim"],
        "mode": mode,
        "seed": args.seed,
        "parameters": parameters,
        "input_features": INPUT_DIM,
        "acoustic_dimensions": 80,
        "spatial_dimensions": 512,
        "original_ipd_dimensions": 3584,
        "microphone_pairs": 28,
        "ipd_frequency_bins": 64,
        "hidden_channels": 64,
        "kernel_size": 3,
        "dilations": [1, 2, 4, 8, 16],
        "dropout": 0.1,
        "receptive_field": model.receptive_field,
        "pca_sha256": full_train.pca_hash,
        "pca_reference_report": str(args.reference_report),
        "pca_reference_sha256": sha256_file(
            args.reference_report
        ),
        "pca_whiten": False,
        "pca_additional_normalization": False,
        "logmel_normalization": str(stats_path),
        "normalization_sha256": sha256_file(stats_path),
        "logmel_audit": str(args.logmel_audit),
        "logmel_audit_sha256": sha256_file(
            args.logmel_audit
        ),
        "train_meetings": [
            r[0] for r in full_train.recordings
        ],
        "dev_meetings": [
            r[0] for r in full_dev.recordings
        ],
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
        "class_weighting": "none",
        "max_grad_norm": 1.0,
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
        "logmel_dir": str(args.logmel_dir),
        "pca_dir": str(args.pca_dir),
        "label_dir": str(args.label_dir),
        "audit_dir": str(args.audit_dir),
        "verify_hashes": args.verify_hashes,
        "dataset_initialization_seconds": dataset_seconds,
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "started_at": utc_now(),
    }

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    save_json(
        output / "config.json",
        config,
    )

    print("\nDATASET AND MODEL VALIDATION")
    print("Training sequences:", len(full_train))
    print("Development sequences:", len(full_dev))
    print("Used training sequences:", len(train_ds))
    print("Used development sequences:", len(dev_ds))
    print("Input dimensions:", INPUT_DIM)
    print("Parameters:", parameters)
    print("Fused dimensions:", spec["fused_dim"])
    print("Receptive field:", model.receptive_field)
    print("Output:", output)

    validate_sample(
        train_ds,
        model,
        INPUT_DIM,
    )

    initial_weights = {
        name: value.detach().clone()
        for name, value in tracked_m2_weights(model).items()
    } if args.smoke else {}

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

        confusion = np.asarray(
            dev_result["confusion_matrix"]
        )

        if int(confusion.sum()) != dev_result["valid_frames"]:

            raise RuntimeError(
                "Confusion matrix count mismatch"
            )

        if mode == "full":

            if dev_result["valid_frames"] != EXPECTED_VALID[
                "development"
            ]:

                raise RuntimeError(
                    "Development frame count mismatch"
                )

            if train_result["valid_frame_occurrences"] != 24287707:

                raise RuntimeError(
                    "Training frame occurrence mismatch"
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
            "confusion_matrix": confusion.tolist(),
            "train_seconds": train_seconds,
            "dev_seconds": dev_seconds,
            "epoch_seconds": train_seconds + dev_seconds,
            "train_loading_seconds": (
                train_progress.loading_seconds
            ),
            "train_nonloading_seconds": max(
                0.0,
                train_seconds - train_progress.loading_seconds,
            ),
            "dev_loading_seconds": (
                dev_progress.loading_seconds
            ),
            "dev_nonloading_seconds": max(
                0.0,
                dev_seconds - dev_progress.loading_seconds,
            ),
        }

        for key in (
            "overlap_ap",
            "overlap_precision",
            "overlap_recall",
            "overlap_f1",
            "macro_f1",
        ):

            record[key] = float(dev_result[key])

        for key in (
            "train_loss",
            "dev_loss",
            "overlap_ap",
            "overlap_precision",
            "overlap_recall",
            "overlap_f1",
            "macro_f1",
        ):

            if not math.isfinite(record[key]):

                raise RuntimeError(
                    f"Nonfinite metric: {key}"
                )

        history.append(record)

        print("\nEPOCH RESULTS")
        print("-" * 65)

        for key in (
            "train_loss",
            "dev_loss",
            "overlap_ap",
            "overlap_f1",
            "macro_f1",
        ):

            print(
                f"{key}: {record[key]:.6f}"
            )

        print(
            "Epoch duration:",
            format_duration(record["epoch_seconds"]),
        )

        if args.benchmark:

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
                "parameters": parameters,
                "dataset_initialization_seconds": dataset_seconds,
                "train_batches": len(train_loader),
                "dev_batches": len(dev_loader),
                "train_seconds": train_seconds,
                "dev_seconds": dev_seconds,
                "train_loading_seconds": (
                    train_progress.loading_seconds
                ),
                "train_loading_percent": (
                    100 * train_progress.loading_seconds
                    / train_seconds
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
                "train_seconds_per_batch": train_per_batch,
                "dev_seconds_per_batch": dev_per_batch,
                "full_train_batches": full_train_batches,
                "full_dev_batches": full_dev_batches,
                "estimated_train_seconds": estimated_train,
                "estimated_dev_seconds": estimated_dev,
                "estimated_epoch_seconds": estimated_epoch,
                "estimated_epoch_hours": (
                    estimated_epoch / 3600
                ),
                "estimated_20_epoch_hours": (
                    estimated_epoch * 20 / 3600
                ),
                "note": (
                    "Approximate extrapolation from subset. "
                    "CPU temperature and caching affect runtime."
                ),
            }

            save_json(
                output / "history.json",
                history,
            )

            save_json(
                output / "benchmark.json",
                benchmark,
            )

            print("\nRUNTIME BENCHMARK")
            print("Estimated training:",
                  format_duration(estimated_train))
            print("Estimated development:",
                  format_duration(estimated_dev))
            print("Estimated epoch:",
                  format_duration(estimated_epoch))
            print(
                "Estimated 20-epoch hours:",
                round(
                    benchmark["estimated_20_epoch_hours"],
                    2,
                ),
            )

            print("No checkpoint saved.")
            print("BENCHMARK COMPLETED")

            return

        improved, should_stop = stopping.update(
            record["overlap_ap"],
            epoch,
        )

        if improved:

            save_checkpoint(
                output / "best_model.pt",
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "dev_metrics": record,
                },
            )

            print("New best checkpoint saved")

        save_json(
            output / "history.json",
            history,
        )

        if should_stop:

            stopped_early = True

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    if args.smoke:

        validate_m2_updates(
            model,
            initial_weights,
        )

        validate_m2_checkpoint(
            output / "best_model.pt",
            model,
            config,
            stopping.best_epoch,
            stopping.best_score,
        )

    best = next(
        r for r in history
        if r["epoch"] == stopping.best_epoch
    )

    elapsed = time.perf_counter() - run_started

    summary = {
        "model": spec["name"],
        "model_name": args.model,
        "seed": args.seed,
        "mode": mode,
        "parameters": parameters,
        "epochs_completed": len(history),
        "best_epoch": stopping.best_epoch,
        "best_overlap_ap": stopping.best_score,
        "best_overlap_f1": best["overlap_f1"],
        "best_macro_f1": best["macro_f1"],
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

    if args.smoke:

        print(f"{spec['name']} SMOKE TEST PASSED")

    else:

        print(f"{spec['name']} TRAINING COMPLETED")

    print("=" * 65)
    print("Best epoch:", stopping.best_epoch)
    print("Best overlap AP:", stopping.best_score)
    print("Best overlap F1:", best["overlap_f1"])
    print("Best macro F1:", best["macro_f1"])
    print("Total duration:", format_duration(elapsed))
    print("Results:", output)


if __name__ == "__main__":

    main()
