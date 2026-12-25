"""Calculate train-only normalization for M3 Pyannote features."""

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

OUTPUT = Path(os.environ.get(
    "M3_STATS_OUTPUT",
    str(AUDIT / "m3_pyannote_train_stats.npz")
))

DIM = 128
BLOCK = 20000
EXPECTED_VALID = 12_147_428


def main():
    train_file = AUDIT / "train_meetings.txt"

    meetings = [
        line.strip()
        for line in train_file.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if len(meetings) != 72 or len(set(meetings)) != 72:
        raise ValueError("Expected 72 unique training meetings")

    if OUTPUT.exists():
        raise FileExistsError(
            "Normalization file already exists: " + str(OUTPUT)
        )

    sums = np.zeros(DIM, dtype=np.float64)
    sums_sq = np.zeros(DIM, dtype=np.float64)
    count = 0

    print("M3 PYANNOTE TRAIN-ONLY NORMALIZATION")
    print("=" * 65)

    for index, meeting in enumerate(meetings, 1):
        feature_path = FEATURES / f"{meeting}_m3_128.npy"
        label_path = LABELS / f"{meeting}_frame_labels.npz"

        x = np.load(
            feature_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        with np.load(label_path, allow_pickle=False) as data:
            mask = data["valid_mask"].astype(bool)

        if x.ndim != 2 or x.shape[1] != DIM:
            raise ValueError(f"{meeting}: invalid shape")

        if x.dtype != np.float32:
            raise ValueError(f"{meeting}: expected float32")

        if len(x) != len(mask):
            raise ValueError(f"{meeting}: frame mismatch")

        meeting_count = 0

        for start in range(0, len(x), BLOCK):
            end = min(start + BLOCK, len(x))

            block_mask = mask[start:end]

            if not block_mask.any():
                continue

            block = np.asarray(
                x[start:end][block_mask],
                dtype=np.float64,
            )

            if not np.isfinite(block).all():
                raise ValueError(
                    f"{meeting}: non-finite features"
                )

            sums += block.sum(axis=0)
            sums_sq += np.square(block).sum(axis=0)

            n = len(block)
            count += n
            meeting_count += n

        print(
            f"[{index:02d}/72] {meeting} | "
            f"Valid frames: {meeting_count:,}",
            flush=True,
        )

    if count != EXPECTED_VALID:
        raise ValueError(
            f"Expected {EXPECTED_VALID:,} valid frames, "
            f"found {count:,}"
        )

    mean = sums / count
    variance = np.maximum(
        sums_sq / count - np.square(mean),
        0.0,
    )
    std = np.sqrt(variance)

    if not np.isfinite(mean).all():
        raise ValueError("Invalid normalization means")

    if not np.isfinite(std).all():
        raise ValueError("Invalid normalization std")

    if np.any(std <= 1e-8):
        raise ValueError(
            "One or more features have nearly zero variance"
        )

    np.savez_compressed(
        OUTPUT,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        count=np.int64(count),
        train_meetings=np.array(meetings),
        feature_dim=np.int64(DIM),
        model=np.array("pyannote/segmentation-3.0"),
        extraction_layer=np.array("classifier_input"),
    )

    print("\nFINAL NORMALIZATION SUMMARY")
    print("=" * 65)
    print("Training meetings:", len(meetings))
    print("Valid training frames:", f"{count:,}")
    print("Feature dimensions:", DIM)
    print("Mean range:", float(mean.min()), float(mean.max()))
    print("Std range:", float(std.min()), float(std.max()))
    print("First five means:", mean[:5])
    print("First five stds:", std[:5])
    print("Saved:", OUTPUT)
    print("\nM3 NORMALIZATION PASS")


if __name__ == "__main__":
    main()
