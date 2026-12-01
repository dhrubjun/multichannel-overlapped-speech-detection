"""Re-evaluate frozen M1-M4 AMI test checkpoints for class-wise error analysis.

Run from repository root:
  python -m scripts.analyze_final_errors --models m4 --seeds 42
  python -m scripts.analyze_final_errors

Saves class metrics, confusion counts, per-meeting breakdown and M3/M4 contrasts.
Never updates model parameters, decision rules, or training checkpoints.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.evaluate_all_models_official import (
    ROOT, OUT, SEEDS, INPUT_DIMS, EXPECTED_VALID,
    split_meetings, checkpoint_path, load_checkpoint, dataset_for,
    calculate_metrics,
)
from src.models.tcn import SpeechTCN
from src.training.evaluation import binary_average_precision

CLASS_NAMES = ("no_speech", "single_speaker", "overlap")
METRICS = ("overlap_ap", "overlap_precision", "overlap_recall", "overlap_f1", "macro_f1")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def meeting_inference(model, dataset, batch_size):
    """One forward pass per frame. Return confusion and binary-overlap scores."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    confusion = np.zeros((3, 3), dtype=np.int64)
    scores, targets = [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            y = batch["labels"]
            good = batch["valid_mask"] & (y != -100)
            if not bool(good.any()):
                continue
            logits = model(batch["features"])
            if logits.shape[:2] != y.shape or logits.shape[-1] != 3:
                raise ValueError(f"Unexpected model output {tuple(logits.shape)}")
            probs = torch.softmax(logits[good], dim=-1)
            y_true = y[good].numpy()
            y_pred = probs.argmax(dim=-1).numpy()
            confusion += np.bincount(3*y_true + y_pred, minlength=9).reshape(3, 3)
            scores.append(probs[:, 2].numpy())
            targets.append(y_true == 2)
    if not scores:
        raise ValueError("No valid frames in meeting")
    return confusion, np.concatenate(scores), np.concatenate(targets)


def check_close(label, got, expected, tolerance=0.000002):
    error = abs(float(got) - float(expected))
    if error > tolerance:
        raise RuntimeError(f"{label}: recomputed {got:.9f} != saved {expected:.9f}; diff={error:.9g}")


def report_markdown(aggregate, paired, by_model, seeds, meetings):
    lines = [
        "# Final held-out test error analysis: M1 to M4",
        "",
        "## Protocol",
        "",
        f"- {len(meetings)} held-out AMI meetings, {EXPECTED_VALID['test']:,} valid frames per seed",
        "- Frozen checkpoints selected by development overlap AP, with unchanged argmax predictions",
        "- Confusion matrix rows: reference label; columns: predicted label",
        "- Classes: 0=no annotated speech, 1=single speaker, 2=overlap",
        "- All metrics computed on valid, non-padded, non-overlapping 200-frame windows",
        "- Test analysis is diagnostic only; no threshold or model tuning",
        "",
        "## Pooled test results, mean across selected seeds",
        "",
        "| Model | Overlap AP | Overlap F1 | Macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for model in by_model:
        metrics = aggregate[model]
        if metrics:
            lines.append(f"| {model.upper()} | {metrics['overlap_ap']:.4f} | {metrics['overlap_f1']:.4f} | {metrics['macro_f1']:.4f} |")
    lines.extend(["", "## Class-wise pooled precision, recall and F1", ""])
    for model in by_model:
        rows = [r for r in by_model[model] if r["class"] in CLASS_NAMES]
        if not rows:
            continue
        lines.extend([f"### {model.upper()}", "", "| Class | Precision | Recall | F1 |", "|---|---:|---:|---:|"])
        for cls in CLASS_NAMES:
            subset = [r for r in rows if r["class"] == cls]
            lines.append(f"| {cls} | {np.mean([r['precision'] for r in subset]):.4f} | {np.mean([r['recall'] for r in subset]):.4f} | {np.mean([r['f1'] for r in subset]):.4f} |")
        lines.append("")
    if paired:
        lines += [
            "## Paired M4 minus M3 meeting-level comparison",
            "",
            "Positive values mean M4 is higher for that metric. Each meeting value is averaged across matched random seeds.",
            "",
            "| Meeting | Δ overlap AP | Δ overlap F1 |",
            "|---|---:|---:|",
        ]
        for r in paired:
            lines.append(f"| {r['meeting']} | {r['delta_overlap_ap']:+.4f} | {r['delta_overlap_f1']:+.4f} |")
        lines.extend(["", "## Interpretation notes", "", "Differences reflect test-set predictions of fixed trained models, not evidence that any particular acoustic property caused the errors.", "The pretrained Pyannote backbone may have seen AMI recordings during pretraining; this limits claims of fully unseen-data generalization.", ""])
    lines += ["## Outputs", "", "- `class_metrics.csv`: pooled per-class precision, recall, F1 and supports for each model and seed", "- `confusion_matrices.csv`: full 3×3 pooled counts for each model and seed", "- `per_meeting_class_metrics.csv`: class metrics by meeting", "- `per_meeting_confusion.csv`: meeting-level confusion counts", "- `m3_m4_meeting_deltas.csv`: matched-seed comparisons", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=tuple(INPUT_DIMS), default=list(INPUT_DIMS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/evaluation/final_models/test_error_analysis")
    parser.add_argument("--reference-dir", type=Path, default=OUT / "test")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.cpu_threads <= 0:
        parser.error("batch-size and cpu-threads must be positive")
    if len(args.models) != len(set(args.models)) or len(args.seeds) != len(set(args.seeds)):
        parser.error("Duplicate models or seeds")
    torch.set_num_threads(args.cpu_threads)

    splits = {s: split_meetings(s) for s in ("train", "development", "test")}
    if [len(splits[s]) for s in ("train", "development", "test")] != [72, 12, 12] or len(set(sum(splits.values(), []))) != 96:
        raise RuntimeError("Official split manifest mismatch")
    meetings = splits["test"]
    reference_rows = read_csv(args.reference_dir / "seed_summary.csv")
    reference = {(row["model"], int(row["seed"])): row for row in reference_rows}
    meeting_reference = {(row["model"], int(row["seed"]), row["meeting"]): row for row in read_csv(args.reference_dir / "per_meeting.csv")}
    target = args.output_dir.resolve()
    if any((target / name).exists() for name in ("class_metrics.csv", "confusion_matrices.csv", "analysis_report.md")):
        raise FileExistsError(f"Output already exists in {target}; use a fresh --output-dir")
    target.mkdir(parents=True, exist_ok=True)

    class_rows, conf_rows, meeting_class_rows, meeting_conf_rows, meeting_score_rows, summaries = [], [], [], [], [], []
    for name in args.models:
        for seed in args.seeds:
            ref = reference.get((name, seed))
            if ref is None or ref.get("split") != "test":
                raise ValueError(f"Missing original test baseline for {name} seed {seed}")
            ckpt = load_checkpoint(checkpoint_path(name, seed))
            cfg = ckpt.get("config", {})
            if int(cfg.get("seed", -1)) != seed or cfg.get("smoke_test") is not False or int(cfg.get("input_features", -1)) != INPUT_DIMS[name]:
                raise ValueError(f"Checkpoint identity mismatch: {name} seed {seed}")
            if set(cfg.get("train_meetings", [])) != set(splits["train"]):
                raise ValueError("Checkpoint train meeting mismatch")
            if set(cfg.get("dev_meetings", cfg.get("development_meetings", []))) != set(splits["development"]):
                raise ValueError("Checkpoint development meeting mismatch")
            model = SpeechTCN(input_features=INPUT_DIMS[name])
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()
            overall = np.zeros((3, 3), dtype=np.int64)
            pooled_scores, pooled_targets = [], []
            print(f"\n{name.upper()} seed={seed}, checkpoint epoch={ckpt['epoch']}", flush=True)
            for i, meeting in enumerate(meetings, 1):
                ds = dataset_for(name, meeting)
                confusion, scores, targets = meeting_inference(model, ds, args.batch_size)
                with np.load(ROOT / "outputs/labels" / f"{meeting}_frame_labels.npz", allow_pickle=False) as data:
                    expected = int(data["valid_mask"].sum())
                if int(confusion.sum()) != expected:
                    raise RuntimeError(f"{meeting}: counted {confusion.sum()} != {expected} valid frames")
                ap = binary_average_precision(scores, targets)
                metrics = calculate_metrics(confusion)
                baseline = meeting_reference.get((name, seed, meeting))
                if baseline is None:
                    raise ValueError(f"Missing earlier per-meeting baseline: {name}/{seed}/{meeting}")
                check_close(f"{name} {seed} {meeting} AP", ap, baseline["overlap_ap"])
                check_close(f"{name} {seed} {meeting} F1", metrics[2]["f1"], baseline["overlap_f1"])
                meeting_score_rows.append({"model": name, "seed": seed, "meeting": meeting, "overlap_ap": ap, "overlap_f1": metrics[2]["f1"]})
                for cls in range(3):
                    m = metrics[cls]
                    meeting_class_rows.append({"model": name, "seed": seed, "meeting": meeting, "class": CLASS_NAMES[cls], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "support": m["support"], "predicted": int(confusion[:, cls].sum())})
                    for pred in range(3):
                        meeting_conf_rows.append({"model": name, "seed": seed, "meeting": meeting, "actual": CLASS_NAMES[cls], "predicted": CLASS_NAMES[pred], "frames": int(confusion[cls, pred])})
                overall += confusion
                pooled_scores.append(scores)
                pooled_targets.append(targets)
                print(f"  {i:02d}/{len(meetings)} {meeting}: AP={ap:.4f} overlap F1={metrics[2]['f1']:.4f}", flush=True)
            valid = int(overall.sum())
            if valid != EXPECTED_VALID["test"] or valid != int(ref["valid_frames"]):
                raise RuntimeError(f"{name} {seed}: wrong test valid-frame count: {valid}")
            pooled_ap = binary_average_precision(np.concatenate(pooled_scores), np.concatenate(pooled_targets))
            pooled_metrics = calculate_metrics(overall)
            macro_f1 = float(np.mean([m["f1"] for m in pooled_metrics]))
            calculated = {"overlap_ap": pooled_ap, "overlap_precision": pooled_metrics[2]["precision"], "overlap_recall": pooled_metrics[2]["recall"], "overlap_f1": pooled_metrics[2]["f1"], "macro_f1": macro_f1}
            for metric, result in calculated.items():
                check_close(f"{name} {seed} pooled {metric}", result, ref[metric])
            for cls in range(3):
                m = pooled_metrics[cls]
                class_rows.append({"model": name, "seed": seed, "class": CLASS_NAMES[cls], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "support": m["support"], "predicted": int(overall[:, cls].sum())})
                for pred in range(3):
                    conf_rows.append({"model": name, "seed": seed, "actual": CLASS_NAMES[cls], "predicted": CLASS_NAMES[pred], "frames": int(overall[cls, pred])})
            summaries.append({"model": name, "seed": seed, **calculated})
            print(f"  VERIFIED pooled AP={pooled_ap:.6f} F1={pooled_metrics[2]['f1']:.6f} macro-F1={macro_f1:.6f}", flush=True)
            del model, pooled_scores, pooled_targets

    paired = []
    if set(("m3", "m4")).issubset(set(args.models)):
        by_key = {(r["model"], r["seed"], r["meeting"]): r for r in meeting_score_rows}
        for meeting in meetings:
            diffs_ap = [by_key[("m4", s, meeting)]["overlap_ap"] - by_key[("m3", s, meeting)]["overlap_ap"] for s in args.seeds]
            diffs_f1 = [by_key[("m4", s, meeting)]["overlap_f1"] - by_key[("m3", s, meeting)]["overlap_f1"] for s in args.seeds]
            paired.append({"meeting": meeting, "delta_overlap_ap": float(np.mean(diffs_ap)), "delta_overlap_f1": float(np.mean(diffs_f1)), "seeds": len(args.seeds)})

    for filename, rows in [
        ("class_metrics.csv", class_rows), ("confusion_matrices.csv", conf_rows),
        ("per_meeting_class_metrics.csv", meeting_class_rows),
        ("per_meeting_confusion.csv", meeting_conf_rows),
        ("m3_m4_meeting_deltas.csv", paired),
    ]:
        write_csv(target / filename, rows)
    aggregate = {name: {metric: float(np.mean([r[metric] for r in summaries if r["model"] == name])) for metric in METRICS} for name in args.models}
    by_model = {name: [r for r in class_rows if r["model"] == name] for name in args.models}
    report = report_markdown(aggregate, paired, by_model, args.seeds, meetings)
    (target / "analysis_report.md").write_text(report, encoding="utf-8")
    (target / "run_config.json").write_text(json.dumps({"split": "test", "models": args.models, "seeds": args.seeds, "no_tuning": True, "reference": str(args.reference_dir)}, indent=2), encoding="utf-8")
    print(f"\nFINAL ERROR ANALYSIS VERIFIED: {target}", flush=True)
    print("See analysis_report.md, class_metrics.csv, confusion_matrices.csv and per-meeting CSVs", flush=True)


if __name__ == "__main__":
    main()
