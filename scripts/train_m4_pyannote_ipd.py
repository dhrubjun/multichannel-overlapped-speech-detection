"""Train SpeechTCN on Pyannote + IPD, AMI 72/12 split."""

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts.m4_dataset import M4Dataset
from src.models.tcn import SpeechTCN
from src.training.engine import train_one_epoch
from src.training.evaluation import evaluate_model
from src.training.early_stopping import EarlyStopping

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "outputs/dataset_audit/official_es_is"
FEATURES = ROOT / "outputs" / "features" / "m3_pyannote_128"
LABELS = ROOT / "outputs/labels"
STATS = AUDIT / "m3_pyannote_train_stats.npz"


def read_split(name):
    path = AUDIT / f"{name}_meetings.txt"
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if min(
        args.epochs, args.batch_size,
        args.patience, args.cpu_threads
    ) < 1:
        parser.error("Training settings must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)

    train_meetings = read_split("train")
    dev_meetings = read_split("development")
    test_meetings = read_split("test")

    if (
        len(train_meetings),
        len(dev_meetings),
        len(test_meetings)
    ) != (72, 12, 12):
        raise RuntimeError("Unexpected official split sizes")

    if len(set(train_meetings + dev_meetings + test_meetings)) != 96:
        raise RuntimeError("Duplicate meetings across partitions")

    with np.load(STATS, allow_pickle=False) as stats:
        if set(stats["train_meetings"].tolist()) != set(train_meetings):
            raise RuntimeError("Normalization provenance mismatch")
        if int(stats["count"]) != 12_147_428:
            raise RuntimeError("Unexpected training normalization count")

    print("Loading official training and development datasets...")

    train_ds = M4Dataset(train_meetings, stride=100)
    dev_ds = M4Dataset(dev_meetings, stride=200)

    full_train_windows = len(train_ds)
    full_dev_windows = len(dev_ds)

    if args.smoke_test:
        train_ds = Subset(train_ds, range(min(16, len(train_ds))))
        dev_ds = Subset(dev_ds, range(min(16, len(dev_ds))))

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

    model = SpeechTCN(input_features=640)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    parameters = sum(p.numel() for p in model.parameters())

    if args.output_dir is None:
        mode = "smoke" if args.smoke_test else "full"
        output = (
            ROOT / "outputs/training/m4_pyannote_ipd_640"
            / f"{mode}_seed{args.seed}"
        )
    else:
        output = args.output_dir.resolve()

    output.mkdir(parents=True, exist_ok=True)

    protected = (
        "config.json", "history.json",
        "best_model.pt", "summary.json",
    )

    if any((output / name).exists() for name in protected):
        raise FileExistsError(
            f"Experiment output already exists: {output}"
        )

    epochs = 1 if args.smoke_test else args.epochs

    config = {
        "model": "SpeechTCN",
        "features": "128_pyannote_512_ipd_4pairs_64bins",
        "input_features": 640,
        "parameters": parameters,
        "train_meetings": train_meetings,
        "dev_meetings": dev_meetings,
        "test_meetings_used": False,
        "normalization_stats": str(STATS),
        "ipd_normalization": "none_as_in_m2",
        "normalization_train_frames": 12_147_428,
        "train_windows": full_train_windows,
        "dev_windows": full_dev_windows,
        "sequence_length": 200,
        "train_stride": 100,
        "dev_stride": 200,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "batch_size": args.batch_size,
        "epochs": epochs,
        "patience": args.patience,
        "class_weighting": "none",
        "checkpoint_metric": "pooled_development_overlap_ap",
        "seed": args.seed,
        "device": "cpu",
        "torch_version": torch.__version__,
        "smoke_test": args.smoke_test,
    }

    (output / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    stopping = EarlyStopping(patience=args.patience)
    history = []

    print("\nM4 PYANNOTE + IPD OFFICIAL DATASET TRAINING", flush=True)
    print("=" * 65, flush=True)
    print("Device: CPU", flush=True)
    print("Input dimensions: 640", flush=True)
    print("Parameters:", parameters, flush=True)
    print("Training meetings:", len(train_meetings), flush=True)
    print("Development meetings:", len(dev_meetings), flush=True)
    print("Training sequences:", len(train_ds), flush=True)
    print("Development sequences:", len(dev_ds), flush=True)
    print("Maximum epochs:", epochs, flush=True)
    print("Class weighting: none", flush=True)

    for epoch in range(1, epochs + 1):
        train_result = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device="cpu",
            max_grad_norm=1.0,
            class_weights=None,
        )

        dev_result = evaluate_model(
            model=model,
            dataloader=dev_loader,
            device="cpu",
        )

        record = {
            "epoch": epoch,
            "train_loss": float(train_result["loss"]),
            "dev_loss": float(dev_result["loss"]),
            "dev_valid_frames": int(dev_result["valid_frames"]),
            "overlap_ap": float(dev_result["overlap_ap"]),
            "overlap_f1": float(dev_result["overlap_f1"]),
            "overlap_precision": float(
                dev_result["overlap_precision"]
            ),
            "overlap_recall": float(dev_result["overlap_recall"]),
            "macro_f1": float(dev_result["macro_f1"]),
            "confusion_matrix":
                dev_result["confusion_matrix"].tolist(),
        }

        history.append(record)

        (output / "history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )

        improved, should_stop = stopping.update(
            record["overlap_ap"], epoch
        )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train loss: {record['train_loss']:.4f} | "
            f"Dev loss: {record['dev_loss']:.4f} | "
            f"Overlap AP: {record['overlap_ap']:.4f} | "
            f"Overlap F1: {record['overlap_f1']:.4f} | "
            f"Macro-F1: {record['macro_f1']:.4f}",
            flush=True,
        )

        if improved:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "dev_metrics": record,
            }, output / "best_model.pt")

            print("  New best checkpoint saved", flush=True)

        if should_stop:
            print(
                f"Early stopping at epoch {epoch}",
                flush=True,
            )
            break

    summary = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "smoke_test": args.smoke_test,
        "epochs_completed": len(history),
        "best_epoch": stopping.best_epoch,
        "best_overlap_ap": stopping.best_score,
        "early_stopped": len(history) < epochs,
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nTRAINING COMPLETED")
    print("Best epoch:", stopping.best_epoch)
    print("Best development AP:", stopping.best_score)
    print("Results:", output)


if __name__ == "__main__":
    main()
