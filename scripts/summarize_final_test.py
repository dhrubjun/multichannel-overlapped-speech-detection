"""Validate frozen final AMI test evaluation and publish compact Git-ready summaries.

From repository root:
  python -m scripts.summarize_final_test
  python -m scripts.summarize_final_test --test-dir outputs/evaluation/final_models/test

Reads already saved evaluator outputs. Never loads checkpoints or reruns predictions.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST = ROOT / "outputs/evaluation/final_models/test"
DEFAULT_OUTPUT = ROOT / "docs/results"
EXPECTED_MODELS = ("m1", "m2", "m3", "m4")
EXPECTED_SEEDS = (42, 43, 44)
EXPECTED_TEST_FRAMES = 2_270_411
METRICS = ("overlap_ap", "overlap_precision", "overlap_recall", "overlap_f1", "macro_f1")


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def parse_float(row, column):
    try:
        return float(row[column])
    except (ValueError, KeyError) as error:
        raise ValueError(f"Invalid or missing {column} in row {row}") from error


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    test_dir = args.test_dir.resolve()
    summary_rows = load_csv(test_dir / "seed_summary.csv")
    meeting_rows = load_csv(test_dir / "per_meeting.csv")
    config_path = test_dir / "evaluation_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing evaluation configuration: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("split") != "test":
        raise ValueError("The evaluation_config.json split is not test")
    if set(config.get("models", [])) != set(EXPECTED_MODELS):
        raise ValueError("Incomplete models in evaluation config")
    if set(map(int, config.get("seeds", []))) != set(EXPECTED_SEEDS):
        raise ValueError("Incomplete seeds in evaluation config")
    if config.get("checkpoint_selection") != "development overlap AP":
        raise ValueError("Unexpected checkpoint selection protocol")
    if config.get("test_used_for_model_selection") is not False:
        raise ValueError("Test split must not be used for model selection")

    manifest = ROOT / "outputs/dataset_audit/official_es_is/test_meetings.txt"
    if not manifest.is_file():
        raise FileNotFoundError(f"Test meeting manifest absent: {manifest}")
    meetings = [s.strip() for s in manifest.read_text(encoding="utf-8").splitlines()
                if s.strip() and not s.lstrip().startswith("#")]
    if len(meetings) != 12 or len(set(meetings)) != 12:
        raise ValueError("Expected exactly 12 unique test meetings")

    expected_runs = {(m, s) for m in EXPECTED_MODELS for s in EXPECTED_SEEDS}
    runs = [(r["model"], int(r["seed"])) for r in summary_rows]
    if len(runs) != 12 or set(runs) != expected_runs:
        raise ValueError(f"Expected 12 unique model-seed rows, got {runs}")
    per_meeting_pairs = defaultdict(dict)
    for r in meeting_rows:
        key = (r["model"], int(r["seed"]))
        meeting = r["meeting"]
        if meeting in per_meeting_pairs[key]:
            raise ValueError(f"Duplicate meeting row: {key} {meeting}")
        per_meeting_pairs[key][meeting] = r
    if set(per_meeting_pairs) != expected_runs:
        raise ValueError("Per-meeting file does not cover 12 model-seed combinations")

    for row in summary_rows:
        key = (row["model"], int(row["seed"]))
        n = int(row["valid_frames"])
        if row.get("split") != "test" or n != EXPECTED_TEST_FRAMES:
            raise ValueError(f"Wrong split or frame count for {key}: {row}")
        group = per_meeting_pairs[key]
        if set(group) != set(meetings):
            raise ValueError(f"Incorrect test meetings for {key}: {set(group) ^ set(meetings)}")
        if sum(int(r["valid_frames"]) for r in group.values()) != n:
            raise ValueError(f"Per-meeting valid frame count mismatch for {key}")
        for metric in METRICS:
            value = parse_float(row, metric)
            if not (0 <= value <= 1):
                raise ValueError(f"{key} {metric} outside [0,1]: {value}")
        for r in group.values():
            for metric in ("overlap_ap", "overlap_f1", "macro_f1"):
                value = parse_float(r, metric)
                if not (0 <= value <= 1):
                    raise ValueError(f"{key} {r['meeting']}: {metric} outside [0,1]")

    aggregated = []
    for model in EXPECTED_MODELS:
        selected = sorted((r for r in summary_rows if r["model"] == model),
                          key=lambda r: int(r["seed"]))
        record = {"model": model, "n_seeds": 3, "valid_test_frames_per_seed": EXPECTED_TEST_FRAMES}
        for metric in METRICS:
            v = [parse_float(r, metric) for r in selected]
            record[f"{metric}_mean"] = mean(v)
            record[f"{metric}_sample_sd"] = stdev(v)
        aggregated.append(record)

    results_dir = args.output_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    compact = results_dir / "final_test_three_seed_summary.csv"
    per_seed = results_dir / "final_test_per_seed.csv"
    per_meeting = results_dir / "final_test_per_meeting.csv"
    write_csv(compact, aggregated, list(aggregated[0]))
    fields = ["model", "seed", "split", "best_epoch", "valid_frames", *METRICS, "loss"]
    write_csv(per_seed, [dict((k, row[k]) for k in fields) for row in summary_rows], fields)
    meeting_fields = list(meeting_rows[0])
    write_csv(per_meeting, meeting_rows, meeting_fields)

    rows_by_model = {r["model"]:r for r in aggregated}
    def fmt(m, key):
        r = rows_by_model[m]
        return f"{r[key + '_mean']:.4f} ± {r[key + '_sample_sd']:.4f}"

    best_ap = max(EXPECTED_MODELS, key=lambda m: rows_by_model[m]["overlap_ap_mean"])
    best_f1 = max(EXPECTED_MODELS, key=lambda m: rows_by_model[m]["overlap_f1_mean"])
    best_macro = max(EXPECTED_MODELS, key=lambda m: rows_by_model[m]["macro_f1_mean"])

    ap1 = rows_by_model["m1"]["overlap_ap_mean"]
    ap2 = rows_by_model["m2"]["overlap_ap_mean"]
    ap3 = rows_by_model["m3"]["overlap_ap_mean"]
    ap4 = rows_by_model["m4"]["overlap_ap_mean"]
    f13 = rows_by_model["m3"]["overlap_f1_mean"]
    f14 = rows_by_model["m4"]["overlap_f1_mean"]

    report = [
        "# Final held-out AMI test evaluation: M1–M4", "",
        "## Protocol", "",
        "- Dataset: 96 AMI ES/IS meetings split into 72 train, 12 development, and 12 held-out test meetings.",
        "- Test evaluation: 12 held-out meetings, 2,270,411 valid frames per seed/model.",
        "- Models: M1 (80 log-Mel), M2 (80 log-Mel + 512 IPD), M3 (128 Pyannote), M4 (128 Pyannote + 512 IPD).",
        "- Checkpoints: seeds 42, 43, 44; each selected solely by highest pooled development overlap AP.",
        "- Evaluation: nonoverlapping 200-frame windows, identical valid-label masks, three-class argmax predictions.",
        "- Overlap AP: calculated from pooled class-2 probabilities over all valid test frames; it is **not** a mean of per-meeting AP values.",
        "- Overlap F1 and macro-F1: calculated from the pooled 3 × 3 confusion matrix for each seed.",
        "- Reported variability: mean ± sample standard deviation over three seeds, not a confidence interval over meetings.",
        "- The test set was not used for model selection or hyperparameter tuning.", "",
        "## Main results", "",
        "| Model | Overlap AP (mean ± SD) | Overlap F1 (mean ± SD) | Macro-F1 (mean ± SD) |",
        "|---|---:|---:|---:|",
    ]
    for m in EXPECTED_MODELS:
        report.append(f"| {m.upper()} | {fmt(m, 'overlap_ap')} | {fmt(m, 'overlap_f1')} | {fmt(m, 'macro_f1')} |")
    report += ["", f"Highest AP: **{best_ap.upper()}**. Highest overlap F1: **{best_f1.upper()}**. Highest macro-F1: **{best_macro.upper()}**.", "",
        "## Paired model comparisons", "",
        f"- M2 versus M1: Δ pooled AP = {ap2-ap1:+.4f} (absolute), evaluated with the same test meetings.",
        f"- M4 versus M3: Δ pooled AP = {ap4-ap3:+.4f} (absolute).",
        f"- M4 versus M3: Δ overlap F1 = {f14-f13:+.4f} (absolute).",
        "- These are descriptive differences across three seeds, not proof of statistical significance.", "",
        "## Meeting-level diagnostics", "",
        "Per-meeting overlap AP and F1 for every seed are included in `docs/results/final_test_per_meeting.csv`.",
        "Review the ES2014a meeting separately because its reported AP is low across several configurations.",
        "Do not use these test diagnostics to retune and reselect models against the same held-out split.", "",
        "## Limitations", "",
        "- Frozen Pyannote Segmentation 3.0 may have seen AMI audio during pretraining; the test split was held out from the course-project TCN training, not necessarily from backbone pretraining.",
        "- The AMI test meetings are clustered within recording sessions. Frames are correlated, and three seeds alone do not characterize meeting-level uncertainty.",
        "- An AP difference close to zero does not establish a generalizable advantage.", "",
        "## Reproduction and data provenance", "",
        "The report was derived from `outputs/evaluation/final_models/test/{seed_summary.csv,per_meeting.csv,evaluation_config.json}`.",
        "The raw AMI recordings, feature files, and model checkpoints are intentionally not committed to Git.",
    ]
    report_path = ROOT / "docs/final_test_evaluation.md"
    report_path.parent.mkdir(exist_ok=True, parents=True)
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("FINAL TEST RESULTS VERIFIED")
    print(f"Models/seeds: {len(summary_rows)}; per-meeting rows: {len(meeting_rows)}")
    print(f"Valid frames per run: {EXPECTED_TEST_FRAMES:,}")
    for m in EXPECTED_MODELS:
        print(f"{m.upper()}: AP={fmt(m, 'overlap_ap')}, overlap F1={fmt(m, 'overlap_f1')}, macro F1={fmt(m, 'macro_f1')}")
    print("Saved:", report_path)
    print("Saved:", compact)
    print("Saved:", per_seed)
    print("Saved:", per_meeting)


if __name__ == "__main__":
    main()
