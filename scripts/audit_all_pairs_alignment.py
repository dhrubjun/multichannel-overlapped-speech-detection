"""Audit alignment of existing M2/M3 and all-pair IPD arrays without extraction.

Run from repository root with python -m scripts.audit_all_pairs_alignment.
Full IPD scans were performed by batch_extract_ipd_all_pairs; this audit
checks current file structure, label grid and sampled cross-feature values.
"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "outputs/dataset_audit/official_es_is"
LABELS = ROOT / "outputs/labels"
SPLITS = {"train": 72, "development": 12, "test": 12}
EXPECTED_VALID = {"train": 12147428, "development": 1920947, "test": 2270411}
PAIRS = list(combinations(range(1, 9), 2))
ORIGINAL = [(1, 5), (2, 6), (3, 7), (4, 8)]
INDICES = [PAIRS.index(pair) for pair in ORIGINAL]
BINS = np.linspace(0, 256, 64, dtype=np.int64).tolist()
FIELDS = ["split", "meeting", "frames", "valid_frames", "sampled_frames",
          "max_legacy_abs_difference", "status", "message"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_meetings():
    result = []
    for split, expected in SPLITS.items():
        ids = [line.strip() for line in
               (AUDIT / f"{split}_meetings.txt").read_text(
                   encoding="utf-8-sig").splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
        require(len(ids) == expected, f"{split}: incorrect split size")
        result.extend((split, meeting) for meeting in ids)
    require(len({m for _, m in result}) == 96, "Duplicate meeting IDs")
    return result


def read_manifest(meetings):
    with (ROOT / "docs/results/all_pairs_ipd_audit.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))
    by_key = {(r["split"], r["meeting"]): r for r in rows}
    require(len(rows) == len(by_key) == 96
            and set(by_key) == set(meetings), "Extraction manifest mismatch")
    for row in rows:
        require(row["status"] in {"extracted", "validated_existing"}
                and row["legacy_comparison"].lower() == "true",
                "Extraction manifest contains unverified meeting")
    return by_key


def check_stats(train_meetings):
    for filename, width in [("m1_logmel_train_stats.npz", 80),
                            ("m3_pyannote_train_stats.npz", 128)]:
        with np.load(AUDIT / filename, allow_pickle=False) as data:
            require(set(data["train_meetings"].tolist()) == set(train_meetings),
                    f"{filename}: incorrect training provenance")
            require(int(data["count"]) == EXPECTED_VALID["train"],
                    f"{filename}: incorrect training frame count")
            mean, std = data["mean"], data["std"]
            require(mean.shape == std.shape == (width,),
                    f"{filename}: incorrect stats dimensions")
            require(np.isfinite(mean).all() and np.isfinite(std).all()
                    and (std > 0).all(), f"{filename}: invalid statistics")


def load_array(path, frames, width):
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    require(x.shape == (frames, width), f"{path.name}: shape {x.shape}")
    require(x.dtype == np.float32, f"{path.name}: dtype {x.dtype}")
    return x


def audit_meeting(meeting, expected_frames, label_dir, m2_dir, m3_dir, ipd_dir):
    with np.load(label_dir / f"{meeting}_frame_labels.npz",
                 allow_pickle=False) as data:
        labels, mask, times = (data[key] for key in
                               ("labels", "valid_mask", "frame_times"))
    n = len(labels)
    require(n == expected_frames and n > 0, "Frame count differs from manifest")
    require(labels.shape == mask.shape == times.shape == (n,),
            "Label, mask or timestamp shape mismatch")
    require(np.isin(mask, [False, True]).all(), "Mask is not binary")
    mask = mask.astype(bool)
    require(np.isin(labels[mask], [0, 1, 2]).all(), "Invalid class on valid frame")
    np.testing.assert_allclose(times, (np.arange(n) + 0.5) * 0.01,
                               rtol=0, atol=1e-9)

    m2 = load_array(m2_dir / f"{meeting}_m2_592.npy", n, 592)
    m3 = load_array(m3_dir / f"{meeting}_m3_128.npy", n, 128)
    path = ipd_dir / f"{meeting}_ipd_3584.npy"
    ipd = load_array(path, n, 3584)
    require(not path.with_suffix(".partial.npy").exists(), "Partial IPD file")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    expected_meta = {
        "meeting": meeting, "n_frames": n, "n_features": 3584,
        "dtype": "float32", "sample_rate": 16000, "window_samples": 400,
        "hop_samples": 160, "n_fft": 512,
        "microphone_pairs": [list(p) for p in PAIRS], "fft_bin_indices": BINS,
        "ipd_components": ["cos", "sin"], "mask_threshold_db": -30.0,
        "feature_order": "pair, frequency_bin, component",
        "legacy_comparison_passed": True, "complete_meeting": True,
        "smoke_test": False,
    }
    for key, value in expected_meta.items():
        require(meta.get(key) == value, f"IPD metadata mismatch: {key}")

    # Sample first, middle, last and a default extraction chunk boundary.
    # No model predictions or test metrics are computed.
    starts = sorted({0, max(0, n // 2 - 100), max(0, n - 200),
                     min(900, max(0, n - 200))})
    sampled, max_error = 0, 0.0
    for start in starts:
        end = min(start + 200, n)
        a, b, spatial = m2[start:end], m3[start:end], ipd[start:end]
        for name, x in [("M2", a), ("M3", b), ("IPD", spatial)]:
            require(np.isfinite(x).all(), f"{name}: non-finite sample at {start}")
        require(np.abs(spatial).max() <= 1.00001, "IPD outside expected range")
        legacy = spatial.reshape(-1, 28, 64, 2)[:, INDICES].reshape(-1, 512)
        np.testing.assert_allclose(legacy, a[:, 80:592], rtol=1e-6, atol=1e-6,
                                   err_msg=f"Legacy mismatch at frame {start}")
        max_error = max(max_error, float(np.abs(legacy - a[:, 80:592]).max()))
        sampled += end - start
    return n, int(mask.sum()), sampled, max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m2-dir", type=Path,
                        default=ROOT / "outputs/features/m2_compact_592")
    parser.add_argument("--m3-dir", type=Path,
                        default=ROOT / "outputs/features/m3_pyannote_128")
    parser.add_argument("--ipd-dir", type=Path,
                        default=Path(r"D:\DeepLearning_AMI\ipd_all_pairs_3584"))
    parser.add_argument("--report", type=Path,
                        default=AUDIT / "all_pairs_alignment_audit.csv")
    args = parser.parse_args()
    for folder in (args.m2_dir, args.m3_dir, args.ipd_dir, LABELS):
        require(folder.is_dir(), f"Directory not found: {folder}")
    meetings = read_meetings()
    manifest = read_manifest(meetings)
    check_stats([m for s, m in meetings if s == "train"])
    args.report.parent.mkdir(parents=True, exist_ok=True)

    passed = 0
    valid_totals = dict.fromkeys(SPLITS, 0)
    with args.report.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for split, meeting in meetings:
            row = {"split": split, "meeting": meeting}
            try:
                n, valid, sampled, error = audit_meeting(
                    meeting, int(manifest[(split, meeting)]["frames"]),
                    LABELS, args.m2_dir, args.m3_dir, args.ipd_dir)
                row.update(frames=n, valid_frames=valid, sampled_frames=sampled,
                           max_legacy_abs_difference=error, status="PASS")
                valid_totals[split] += valid
                passed += 1
                print(f"PASS {meeting}: {n:,} frames, {valid:,} valid, "
                      f"legacy max error {error:.3g}", flush=True)
            except Exception as exc:
                row.update(status="FAIL", message=str(exc))
                print(f"FAIL {meeting}: {exc}", flush=True)
            writer.writerow(row)
            file.flush()
    print(f"Completed: {passed}/96")
    for split, expected in EXPECTED_VALID.items():
        print(f"{split}: {valid_totals[split]:,} valid / {expected:,} expected")
    print(f"Report: {args.report}")
    if passed != 96 or valid_totals != EXPECTED_VALID:
        raise SystemExit("ALIGNMENT AUDIT FAILED")
    print("ALIGNMENT AUDIT PASSED")


if __name__ == "__main__":
    main()
