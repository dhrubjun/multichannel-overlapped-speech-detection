"""Audit all official AMI M3 Pyannote feature arrays."""

import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "outputs/dataset_audit/official_es_is"
FEATURES = Path(os.environ.get(
    "M3_FEATURE_DIR",
    str(ROOT / "outputs/features/m3_pyannote_128")
))
LABELS = ROOT / "outputs/labels"
REPORT = Path(os.environ.get(
    "M3_AUDIT_REPORT",
    str(ROOT / "docs/results/m3_pyannote_feature_audit.csv")
))

SPLITS = {
    "train": 72,
    "development": 12,
    "test": 12,
}

EXPECTED_DIM = 128
BLOCK = 20000

rows = []
meetings = {}
failures = []


for split, expected_count in SPLITS.items():
    path = AUDIT / f"{split}_meetings.txt"

    if not path.is_file():
        raise FileNotFoundError(path)

    names = [
        line.strip()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if len(names) != expected_count:
        raise ValueError(
            f"{split}: expected {expected_count}, got {len(names)}"
        )

    meetings[split] = names

all_meetings = sum(meetings.values(), [])

if len(all_meetings) != 96:
    raise ValueError("Expected 96 meetings")

if len(set(all_meetings)) != 96:
    raise ValueError("Duplicate meetings across splits")


def validate(meeting, split):
    feature_file = FEATURES / f"{meeting}_m3_128.npy"
    metadata_file = FEATURES / f"{meeting}_m3_128.json"
    label_file = LABELS / f"{meeting}_frame_labels.npz"

    for path in (feature_file, metadata_file, label_file):
        if not path.is_file():
            raise FileNotFoundError(path)

    x = np.load(
        feature_file,
        mmap_mode="r",
        allow_pickle=False,
    )

    if x.ndim != 2 or x.shape[1] != EXPECTED_DIM:
        raise ValueError(f"Invalid shape: {x.shape}")

    if x.dtype != np.float32:
        raise ValueError(f"Invalid dtype: {x.dtype}")

    with np.load(label_file, allow_pickle=False) as data:
        labels = data["labels"]
        valid = data["valid_mask"]
        times = data["frame_times"]

    n = len(labels)

    if x.shape[0] != n:
        raise ValueError(
            f"Feature/label mismatch: {x.shape[0]} vs {n}"
        )

    if len(valid) != n or len(times) != n:
        raise ValueError("Label array length mismatch")

    expected_times = (
        np.arange(n, dtype=np.float64) + 0.5
    ) * 0.01

    if not np.allclose(
        times,
        expected_times,
        atol=1e-9,
        rtol=0,
    ):
        raise ValueError("Incorrect AMI timestamps")

    metadata = json.loads(
        metadata_file.read_text(encoding="utf-8")
    )

    required = {
        "meeting": meeting,
        "model": "pyannote/segmentation-3.0",
        "model_layer": "classifier_input",
        "n_frames": n,
        "feature_dim": EXPECTED_DIM,
        "sample_rate": 16000,
        "chunk_seconds": 10,
        "hop_seconds": 5,
        "alignment": "linear_interpolation_mean_overlap",
        "features_complete": True,
    }

    for key, expected in required.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"Metadata mismatch: {key}: "
                f"{metadata.get(key)} != {expected}"
            )

    if not np.isclose(
        metadata["native_frame_step"],
        0.016875,
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("Incorrect native frame step")

    if not np.isclose(
        metadata["native_receptive_field_duration"],
        0.0619375,
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("Incorrect receptive-field duration")

    if metadata["min_chunk_contributions"] < 1:
        raise ValueError("Uncovered frames reported")

    if metadata["max_chunk_contributions"] > 3:
        raise ValueError("Unexpected chunk contributions")

    # Scan every feature value without loading all meetings
    # or the whole recording into memory.
    total_sum = 0.0
    total_sq = 0.0
    total_values = 0

    for start in range(0, n, BLOCK):
        block = np.asarray(x[start:start + BLOCK])

        if not np.isfinite(block).all():
            raise ValueError(
                f"NaN/Inf found near frame {start}"
            )

        b = block.astype(np.float64)

        total_sum += b.sum()
        total_sq += np.square(b).sum()
        total_values += b.size

    mean = total_sum / total_values
    variance = max(
        0.0,
        total_sq / total_values - mean**2,
    )

    return {
        "meeting": meeting,
        "split": split,
        "frames": n,
        "valid_frames": int(valid.sum()),
        "feature_dim": EXPECTED_DIM,
        "dtype": str(x.dtype),
        "feature_mean": mean,
        "feature_std": float(np.sqrt(variance)),
        "status": "PASS",
        "error": "",
    }


print("M3 PYANNOTE FEATURE DATASET AUDIT")
print("=" * 65)

for split, names in meetings.items():
    print(f"\n{split.upper()} ({len(names)} meetings)")

    for meeting in names:
        try:
            row = validate(meeting, split)
            rows.append(row)
            print(
                f"[PASS] {meeting} "
                f"| {row['frames']} frames"
            )

        except Exception as exc:
            message = str(exc)
            failures.append((meeting, message))

            rows.append({
                "meeting": meeting,
                "split": split,
                "status": "FAIL",
                "error": message,
            })

            print(f"[FAIL] {meeting}: {message}")

# Check for unexpected top-level feature files.
expected_names = {
    f"{meeting}_m3_128.npy"
    for meeting in all_meetings
}

actual_names = {
    path.name
    for path in FEATURES.glob("*_m3_128.npy")
}

unexpected = sorted(actual_names - expected_names)

if unexpected:
    print("\nUnexpected feature files:", unexpected)
    failures.append(("EXTRA_FILES", str(unexpected)))

REPORT.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "meeting",
    "split",
    "frames",
    "valid_frames",
    "feature_dim",
    "dtype",
    "feature_mean",
    "feature_std",
    "status",
    "error",
]

with REPORT.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames,
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(rows)

passed = sum(row["status"] == "PASS" for row in rows)

print("\nFINAL SUMMARY")
print("=" * 65)
print("Meetings expected:", 96)
print("Meetings passed:", passed)
print("Meetings failed:", len(failures))
print("Report:", REPORT)

for split in SPLITS:
    valid_rows = [
        row for row in rows
        if row["split"] == split
        and row["status"] == "PASS"
    ]

    frames = sum(row["frames"] for row in valid_rows)
    valid = sum(row["valid_frames"] for row in valid_rows)

    print(
        f"{split}: "
        f"{len(valid_rows)} meetings, "
        f"{frames:,} frames, "
        f"{valid:,} valid"
    )

if failures:
    raise SystemExit("M3 FEATURE DATASET AUDIT FAILED")

print("\nM3 FEATURE DATASET AUDIT PASS")
