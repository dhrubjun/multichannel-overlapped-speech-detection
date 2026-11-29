"""Summarize the official AMI M2 two-pair, 128-bin experiment."""

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/training/m2_2pair128"
DOC = ROOT / "docs/m2_2pair128_official_results.md"
CSV = ROOT / "docs/results/m2_2pair128_three_seed_summary.csv"

METRICS = (
    "overlap_ap",
    "overlap_precision",
    "overlap_recall",
    "overlap_f1",
    "macro_f1",
    "dev_loss",
)

SEEDS = (42, 43, 44)

rows = []
configs = []


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


for seed in SEEDS:
    folder = BASE / f"full_seed{seed}"

    for filename in (
        "config.json",
        "history.json",
        "summary.json",
        "best_model.pt",
    ):
        if not (folder / filename).is_file():
            raise FileNotFoundError(folder / filename)

    config = read_json(folder / "config.json")
    history = read_json(folder / "history.json")
    summary = read_json(folder / "summary.json")

    if config["seed"] != seed:
        raise ValueError(f"Seed {seed}: incorrect seed")

    if config["input_features"] != 592:
        raise ValueError(f"Seed {seed}: incorrect dimensions")

    if config["parameters"] != 161667:
        raise ValueError(f"Seed {seed}: incorrect parameter count")

    if config["class_weighting"] != "none":
        raise ValueError(f"Seed {seed}: unexpected class weights")

    if config["test_meetings_used"] is not False:
        raise ValueError("Test data must not be used")

    if config["smoke_test"] is not False:
        raise ValueError("Expected full training")

    if (
        len(config["train_meetings"]) != 72
        or len(config["dev_meetings"]) != 12
    ):
        raise ValueError("Incorrect train/development split")

    if len(history) != summary["epochs_completed"]:
        raise ValueError(f"Seed {seed}: incomplete history")

    best_epoch = int(summary["best_epoch"])

    best = next(
        (h for h in history if h["epoch"] == best_epoch),
        None,
    )

    if best is None:
        raise ValueError(f"Seed {seed}: missing best epoch")

    if abs(
        best["overlap_ap"] - summary["best_overlap_ap"]
    ) > 1e-7:
        raise ValueError(f"Seed {seed}: best AP mismatch")

    if abs(
        max(h["overlap_ap"] for h in history)
        - best["overlap_ap"]
    ) > 1e-7:
        raise ValueError(f"Seed {seed}: wrong selected epoch")

    row = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
    }

    for metric in METRICS:
        row[metric] = float(best[metric])

    rows.append(row)
    configs.append(config)


# Check reproducibility settings across all seeds.
settings = (
    "input_features",
    "parameters",
    "features",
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
    "epochs",
    "patience",
    "class_weighting",
    "checkpoint_metric",
)

for key in settings:
    values = [
        json.dumps(config.get(key), sort_keys=True)
        for config in configs
    ]
    if len(set(values)) != 1:
        raise ValueError(f"Configuration mismatch: {key}")

means = {
    metric: statistics.mean(r[metric] for r in rows)
    for metric in METRICS
}

sds = {
    metric: statistics.stdev(r[metric] for r in rows)
    for metric in METRICS
}

if DOC.exists() or CSV.exists():
    raise FileExistsError(
        "Report already exists. Review before overwriting."
    )

DOC.parent.mkdir(parents=True, exist_ok=True)
CSV.parent.mkdir(parents=True, exist_ok=True)

with CSV.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0]),
    )
    writer.writeheader()
    writer.writerows(rows)


def f(value):
    return f"{value:.4f}"


report = [
    "# M2: Two Microphone Pairs and 128 FFT Bins",
    "",
    "## 1. Objective",
    "",
    "Evaluate whether increasing frequency-bin resolution",
    "from 64 to 128 bins improves overlapped speech detection",
    "when using two microphone pairs.",
    "",
    "Compare this configuration with four microphone pairs",
    "and 64 bins at equal input dimensionality.",
    "",
    "Only development results are reported here.",
    "The held-out test split was not evaluated.",
    "",
    "## 2. Feature configuration",
    "",
    "| Parameter | Value |",
    "|---|---|",
    "| Dataset | AMI ES/IS, 72/12/12 split |",
    "| Log-Mel | 80, microphone 01 |",
    "| Microphone pairs | 01-05, 02-06 |",
    "| FFT bins per pair | 128 selected from 257 |",
    "| IPD representation | cos(IPD), sin(IPD) |",
    "| IPD energy mask | -30 dB |",
    "| Spatial features | 2 × 128 × 2 = 512 |",
    "| Total features | 592 |",
    "| Frame hop | 10 ms |",
    "| Architecture | SpeechTCN |",
    "| Parameters | 161,667 |",
    "",
    "The selected features were extracted from existing",
    "2,136-dimensional M2 arrays. No new audio",
    "preprocessing or STFT extraction was required.",
    "",
    "## 3. Training protocol",
    "",
    "| Parameter | Value |",
    "|---|---|",
    "| Training meetings | 72 |",
    "| Development meetings | 12 |",
    "| Test meetings | 12, unused |",
    "| Seeds | 42, 43, 44 |",
    "| Device | CPU |",
    "| Sequence length | 200 frames |",
    "| Training stride | 100 frames |",
    "| Development stride | 200 frames |",
    "| Batch size | 8 |",
    "| Optimizer | AdamW |",
    "| Learning rate | 0.001 |",
    "| Weight decay | 0.0001 |",
    "| Maximum epochs | 20 |",
    "| Early stopping patience | 5 |",
    "| Loss | Masked unweighted cross-entropy |",
    "| Checkpoint selection | Pooled development overlap AP |",
    "",
    "Log-Mel features were normalized using the",
    "training-only M1 normalization statistics.",
    "",
    "## 4. Three-seed results",
    "",
    "Metrics are taken from the epoch selected by",
    "maximum pooled development overlap AP.",
    "",
    "| Seed | Best epoch | Epochs run | Overlap AP | "
    "Precision | Recall | Overlap F1 | Macro-F1 | Dev loss |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]

for r in rows:
    report.append(
        f"| {r['seed']} | {r['best_epoch']} | "
        f"{r['epochs_completed']} | "
        f"{f(r['overlap_ap'])} | "
        f"{f(r['overlap_precision'])} | "
        f"{f(r['overlap_recall'])} | "
        f"{f(r['overlap_f1'])} | "
        f"{f(r['macro_f1'])} | "
        f"{f(r['dev_loss'])} |"
    )

report += [
    "",
    "### Mean and sample standard deviation",
    "",
    "| Metric | Mean ± SD |",
    "|---|---:|",
]

for metric in METRICS:
    report.append(
        f"| {metric} | "
        f"{f(means[metric])} ± {f(sds[metric])} |"
    )

report += [
    "",
    "## 5. Comparison with earlier experiments",
    "",
    "| Model | Features | Parameters | Overlap AP | "
    "Overlap F1 | Macro-F1 |",
    "|---|---:|---:|---:|---:|---:|",
    "| M1 log-Mel | 80 | 128,899 | "
    "0.5735 | 0.5187 | 0.7411 |",
    "| M2: 2 pairs × 64 bins | 336 | 145,283 | "
    "0.6661 | 0.6135 | 0.7757 |",
    f"| M2: 2 pairs × 128 bins | 592 | 161,667 | "
    f"{f(means['overlap_ap'])} | "
    f"{f(means['overlap_f1'])} | "
    f"{f(means['macro_f1'])} |",
    "| M2: 4 pairs × 64 bins | 592 | 161,667 | "
    "0.7058 | 0.6347 | 0.7849 |",
    "",
    "Previous model means are from the corresponding",
    "official-split three-seed experiment reports.",
    "",
    f"AP improvement over 2 pairs × 64 bins: "
    f"{means['overlap_ap'] - 0.6661:+.4f}.",
    "",
    f"AP difference relative to 4 pairs × 64 bins: "
    f"{means['overlap_ap'] - 0.7058:+.4f}.",
    "",
    "The two 592-feature models have equal parameter",
    "counts but different microphone and frequency",
    "selections. Results suggest that the four-pair",
    "configuration performs better in this setting.",
    "",
    "These development results are descriptive.",
    "No statistical significance test was performed.",
    "",
    "## 6. Reproducibility",
    "",
    "Implementation files:",
    "",
    "- `scripts/convert_m2_2136_to_2pair128.py`",
    "- `scripts/train_m2_2pair128.py`",
    "- `scripts/summarize_m2_2pair128.py`",
    "- `run_m2_2pair128_all_seeds.ps1`",
    "",
    "Large feature arrays and checkpoints remain local.",
    "They are excluded from the Git repository.",
    "",
    "The held-out test data will be used only for",
    "final evaluation after model selection.",
]

DOC.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)

print("\nM2 TWO-PAIR, 128-BIN SUMMARY")
print("=" * 45)

for metric in METRICS:
    print(
        f"{metric}: "
        f"{means[metric]:.6f} ± {sds[metric]:.6f}"
    )

print("\nReport:", DOC)
print("CSV:", CSV)
print("\nREPORT GENERATION COMPLETED")
