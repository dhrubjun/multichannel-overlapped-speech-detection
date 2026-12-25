"""Resumable extraction of 28-pair IPD for official AMI meetings."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time

from itertools import combinations
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "outputs/dataset_audit/official_es_is"
LABELS = ROOT / "outputs/labels"

AMI_ROOT = Path(r"D:\amicorpus")
OUTPUT = Path(r"D:\DeepLearning_AMI\ipd_all_pairs_3584")

PAIRS = [
    [i, j] for i, j in combinations(range(1, 9), 2)
]

BINS = np.linspace(0, 256, 64, dtype=np.int64).tolist()

WIDTH = 3584
SPLITS = {"train": 72, "development": 12, "test": 12}


def read_meetings():
    meetings = []

    for split, expected in SPLITS.items():
        path = AUDIT / f"{split}_meetings.txt"

        ids = [
            line.strip()
            for line in path.read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

        if len(ids) != expected:
            raise ValueError(f"{split}: unexpected meeting count")

        meetings.extend((split, m) for m in ids)

    if len(set(m for _, m in meetings)) != 96:
        raise ValueError("Duplicate or missing meeting IDs")

    return meetings


def frame_count(meeting):
    path = LABELS / f"{meeting}_frame_labels.npz"

    with np.load(path, allow_pickle=False) as data:
        n = len(data["labels"])

        if (
            n < 1
            or len(data["valid_mask"]) != n
            or len(data["frame_times"]) != n
        ):
            raise ValueError("Invalid label arrays")

        return n


def validate(meeting, expected_frames, output_dir):

    path = output_dir / f"{meeting}_ipd_3584.npy"
    meta_path = path.with_suffix(".json")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    checks = [
        meta.get("meeting") == meeting,
        meta.get("n_frames") == expected_frames,
        meta.get("n_features") == WIDTH,
        meta.get("dtype") == "float32",
        meta.get("microphone_pairs") == PAIRS,
        meta.get("fft_bin_indices") == BINS,
        meta.get("sample_rate") == 16000,
        meta.get("window_samples") == 400,
        meta.get("hop_samples") == 160,
        meta.get("n_fft") == 512,
        meta.get("mask_threshold_db") == -30.0,
        meta.get("ipd_components") == ["cos", "sin"],
        meta.get("feature_order") == (
            "pair, frequency_bin, component"
        ),
        meta.get("complete_meeting") is True,
        meta.get("smoke_test") is False,
    ]

    if not all(checks):
        raise ValueError("Metadata validation failed")

    x = np.load(
        path, mmap_mode="r", allow_pickle=False
    )

    if x.shape != (expected_frames, WIDTH):
        raise ValueError(f"Incorrect shape: {x.shape}")

    if x.dtype != np.float32:
        raise ValueError(f"Incorrect dtype: {x.dtype}")

    for start in range(0, len(x), 2048):
        chunk = x[start:start + 2048]

        if not np.isfinite(chunk).all():
            raise ValueError("Non-finite IPD values")

        if np.abs(chunk).max() > 1.00001:
            raise ValueError("IPD values outside expected range")

    del chunk, x

    return (
        path.stat().st_size / 1024**3,
        meta.get("legacy_comparison_passed", False),
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-meeting", type=str, default=None)
    parser.add_argument("--chunk-frames", type=int, default=1000)
    parser.add_argument("--ami-root", type=Path, default=AMI_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--min-free-gib", type=float, default=5.0)

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if args.chunk_frames < 1 or args.min_free_gib < 0:
        parser.error("Invalid chunk size or storage margin")

    output_dir = args.output_dir.resolve()

    if not output_dir.is_dir():
        raise FileNotFoundError(output_dir)

    meetings = read_meetings()

    if args.start_meeting is not None:
        ids = [m for _, m in meetings]

        if args.start_meeting not in ids:
            raise ValueError(
                f"Unknown meeting: {args.start_meeting}"
            )

        start_index = ids.index(args.start_meeting)

        print(
            f"Resuming from meeting {start_index + 1}/96: "
            f"{args.start_meeting}"
        )

        meetings = meetings[start_index:]

    if args.limit is not None:
        meetings = meetings[:args.limit]

    report = AUDIT / (
        f"ipd_all_pairs_audit_{time.time_ns()}.csv"
    )

    completed = 0
    batch_start = time.perf_counter()

    with report.open("w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "split", "meeting", "frames",
            "status", "size_gib", "seconds",
            "legacy_comparison", "message",
        ])

        file.flush()

        for index, (split, meeting) in enumerate(meetings, 1):

            start_time = time.perf_counter()
            n = 0

            print(
                f"\n[{index}/{len(meetings)}] "
                f"{split}: {meeting}",
                flush=True,
            )

            try:
                n = frame_count(meeting)

                path = output_dir / f"{meeting}_ipd_3584.npy"
                meta = path.with_suffix(".json")
                partial = path.with_suffix(".partial.npy")

                if partial.exists():
                    raise RuntimeError(
                        f"Incomplete extraction found: {partial}"
                    )

                if path.exists() or meta.exists():

                    if not path.exists() or not meta.exists():
                        raise RuntimeError("Incomplete output files")

                    status = "validated_existing"

                else:

                    free = shutil.disk_usage(output_dir).free
                    required = n * WIDTH * 4

                    if free < required + args.min_free_gib * 1024**3:
                        raise OSError("Insufficient free disk space")

                    cmd = [
                        sys.executable,
                        "-m",
                        "scripts.extract_ipd_all_pairs",
                        "--meeting", meeting,
                        "--ami-root", str(args.ami_root),
                        "--output-dir", str(output_dir),
                        "--chunk-frames", str(args.chunk_frames),
                    ]

                    subprocess.run(cmd, cwd=ROOT, check=True)

                    status = "extracted"

                size, legacy = validate(meeting, n, output_dir)

                elapsed = time.perf_counter() - start_time

                writer.writerow([
                    split, meeting, n, status,
                    round(size, 4), round(elapsed, 2),
                    legacy, "",
                ])

                file.flush()
                completed += 1

                print(
                    f"PASS: {meeting} | {size:.3f} GiB | "
                    f"{elapsed:.1f} s | "
                    f"Legacy comparison: {legacy}",
                    flush=True,
                )

            except Exception as exc:

                writer.writerow([
                    split, meeting, n, "failed", "",
                    round(time.perf_counter() - start_time, 2),
                    "", str(exc),
                ])

                file.flush()

                print(f"FAILED: {meeting}: {exc}")
                print("Audit report:", report)
                raise

    elapsed = time.perf_counter() - batch_start

    print("\nBATCH EXTRACTION AND VALIDATION COMPLETED")
    print(f"Completed: {completed}/{len(meetings)}")
    print(f"Total time: {elapsed / 60:.2f} minutes")
    print("Audit report:", report)


if __name__ == "__main__":
    main()
