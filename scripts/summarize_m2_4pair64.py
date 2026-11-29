"""Summarize official AMI M2 4-pair x 64-bin CPU experiments."""

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/training/m2_compact_592"

DOC = ROOT / "docs/m2_4pair64_official_results.md"
CSV = ROOT / "docs/results/m2_4pair64_three_seed_summary.csv"

SEEDS = (42, 43, 44)

METRICS = [
    "overlap_ap",
    "overlap_precision",
    "overlap_recall",
    "overlap_f1",
    "macro_f1",
    "dev_loss",
]

rows = []
configs = []

for seed in SEEDS:
    folder = BASE / f"full_seed{seed}"

    required = [
        "config.json",
        "history.json",
        "summary.json",
        "best_model.pt",
    ]

    for name in required:
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)

    config = json.loads(
        (folder / "config.json").read_text(encoding="utf-8")
    )

    history = json.loads(
        (folder / "history.json").read_text(encoding="utf-8")
    )

    summary = json.loads(
        (folder / "summary.json").read_text(encoding="utf-8")
    )

    if config["seed"] != seed:
        raise ValueError(f"Incorrect seed in config: {seed}")

    if int(config["input_features"]) != 592:
        raise ValueError("Expected 592 input features")

    if int(config["parameters"]) != 161667:
        raise ValueError("Unexpected model parameter count")

    if config["class_weighting"] != "none":
        raise ValueError("Unexpected class weighting")

    if not (
        len(config["train_meetings"]) == 72
        and len(config["dev_meetings"]) == 12
    ):
        raise ValueError("Incorrect official AMI split")

    if config["test_meetings_used"] is not False:
        raise ValueError("Test split must remain untouched")

    best_epoch = int(summary["best_epoch"])

    matches = [
        item for item in history
        if int(item["epoch"]) == best_epoch
    ]

    if len(matches) != 1:
        raise ValueError(f"Missing best epoch for seed {seed}")

    best = matches[0]

    if len(history) != int(summary["epochs_completed"]):
        raise ValueError("History length mismatch")

    if not abs(
        float(best["overlap_ap"])
        - float(summary["best_overlap_ap"])
    ) < 1e-7:
        raise ValueError("Best AP does not match summary")

    row = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
    }

    for metric in METRICS:
        row[metric] = float(best[metric])

    rows.append(row)
    configs.append(config)

# Check experimental settings are identical across seeds.
settings = [
    "input_features",
    "parameters",
    "train_meetings",
    "dev_meetings",
    "normalization_train_frames",
    "sequence_length",
    "train_stride",
    "dev_stride",
    "optimizer",
    "learning_rate",
    "weight_decay",
    "batch_size",
    "patience",
    "class_weighting",
    "checkpoint_metric",
]

for setting in settings:
    values = [json.dumps(c.get(setting), sort_keys=True) for c in configs]
    if len(set(values)) != 1:
        raise ValueError(f"Configuration mismatch: {setting}")

means = {
    metric: statistics.mean(row[metric] for row in rows)
    for metric in METRICS
}

sds = {
    metric: statistics.stdev(row[metric] for row in rows)
    for metric in METRICS
}

DOC.parent.mkdir(parents=True, exist_ok=True)
CSV.parent.mkdir(parents=True, exist_ok=True)

if DOC.exists() or CSV.exists():
    raise FileExistsError(
        "Report already exists. Review it before overwriting."
    )

with CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

def fmt(value):
    return f"{value:.4f}"

report = [
    "# M2: Four Microphone Pairs and 64 FFT Bins",
    "",
    "## 1. Objective",
    "",
    "Evaluate whether using four microphone pairs improves",
    "frame-wise overlapped speech detection compared with",
    "the previously completed two-pair, 64-bin M2 model.",
    "",
    "Results are development-only; the held-out test set",
    "was not evaluated.",
    "",
    "## 2. Feature configuration",
    "",
    "| Parameter | Value |",
    "|---|---|",
    "| Dataset | AMI ES/IS, official 72/12/12 split |",
    "| Log-Mel | 80 features, microphone 01 |",
    "| Microphone pairs | 01-05, 02-06, 03-07, 04-08 |",
    "| FFT bins | 64 uniformly selected from 257 |",
    "| IPD | cos(IPD), sin(IPD), -30 dB mask |",
    "| IPD features | 4 × 64 × 2 = 512 |",
    "| Total features | 592 |",
    "| Frame hop | 10 ms |",
    "| Model | SpeechTCN |",
    "| Parameters | 161,667 |",
    "",
    "Features were derived from the existing 2,136-feature",
    "M2 arrays without repeating STFT or IPD extraction.",
    "Compatibility with the earlier 336-feature arrays was",
    "checked during conversion at sampled frame positions.",
    "",
    "## 3. Training configuration",
    "",
    "| Parameter | Value |",
    "|---|---|",
    "| Hardware | Laptop CPU |",
    "| Seeds | 42, 43, 44 |",
    "| Training meetings | 72 |",
    "| Development meetings | 12 |",
    "| Sequence length | 200 frames |",
    "| Training stride | 100 frames |",
    "| Development stride | 200 frames |",
    "| Batch size | 8 |",
    "| Optimizer | AdamW |",
    "| Learning rate | 0.001 |",
    "| Weight decay | 0.0001 |",
    "| Maximum epochs | 20 |",
    "| Early stopping patience | 5 |",
    "| Loss | Unweighted masked cross-entropy |",
    "| Checkpoint metric | Development overlap AP |",
    "",
    "Only log-Mel features were normalized using",
    "training-derived M1 normalization statistics.",
    "",
    "## 4. Results",
    "",
    "All results below correspond to the checkpoint",
    "selected by maximum development overlap AP.",
    "",
    "| Seed | Best epoch | Epochs run | Overlap AP | "
    "Precision | Recall | Overlap F1 | Macro-F1 | Dev loss |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]

for row in rows:
    report.append(
        f"| {row['seed']} | {row['best_epoch']} | "
        f"{row['epochs_completed']} | "
        f"{fmt(row['overlap_ap'])} | "
        f"{fmt(row['overlap_precision'])} | "
        f"{fmt(row['overlap_recall'])} | "
        f"{fmt(row['overlap_f1'])} | "
        f"{fmt(row['macro_f1'])} | "
        f"{fmt(row['dev_loss'])} |"
    )

report += [
    "",
    "### Three-seed mean ± sample standard deviation",
    "",
    "| Metric | Mean ± SD |",
    "|---|---:|",
]

for metric in METRICS:
    report.append(
        f"| {metric} | "
        f"{fmt(means[metric])} ± {fmt(sds[metric])} |"
    )

report += [
    "",
    "## 5. Comparison with previous experiments",
    "",
    "| Model | Dimensions | Mean overlap AP | "
    "Mean overlap F1 | Mean macro-F1 |",
    "|---|---:|---:|---:|---:|",
    "| M1 log-Mel | 80 | 0.5735 | 0.5187 | 0.7411 |",
    "| M2, 2 pairs × 64 bins | 336 | 0.6661 | 0.6135 | 0.7757 |",
    f"| M2, 4 pairs × 64 bins | 592 | "
    f"{fmt(means['overlap_ap'])} | "
    f"{fmt(means['overlap_f1'])} | "
    f"{fmt(means['macro_f1'])} |",
    "",
    "The M1 and M2-336 means come from the previously",
    "documented official-split experiments.",
    "",
    f"Overlap AP difference vs M2-336: "
    f"{means['overlap_ap'] - 0.6661:+.4f}.",
    "",
    "This is a development-set comparison across three",
    "training seeds, not a statistical significance test.",
    "The models differ in parameter count, so improvement",
    "cannot be attributed solely to the extra microphone pairs.",
    "",
    "## 6. Reproducibility",
    "",
    "Relevant implementation files:",
    "",
    "- `scripts/convert_m2_2136_to_592.py`",
    "- `scripts/train_m2_compact_592.py`",
    "- `scripts/summarize_m2_4pair64.py`",
    "- `src/models/tcn.py`",
    "- `src/training/engine.py`",
    "- `src/training/evaluation.py`",
    "",
    "Large feature arrays and model checkpoints remain local",
    "and must not be committed to Git.",
    "",
    "Development checkpoint selection used overlap AP.",
    "The held-out test partition remains reserved for final",
    "evaluation after the experiment choices are finalized.",
    "",
]

DOC.write_text("\n".join(report) + "\n", encoding="utf-8")

print("M2 FOUR-PAIR EXPERIMENT SUMMARY")
print("=" * 55)

for metric in METRICS:
    print(f"{metric}: {means[metric]:.4f} ± {sds[metric]:.4f}")

print()
print("Report:", DOC)
print("CSV:", CSV)
print("THREE-SEED SUMMARY GENERATED")
