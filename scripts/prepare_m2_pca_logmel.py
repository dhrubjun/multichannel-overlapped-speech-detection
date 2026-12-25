"""Prepare existing 80-dimensional Log-Mel features for M2-PCA."""

import argparse
import csv
import os
import tempfile
import time

from pathlib import Path

import numpy as np

from scripts.all_pairs_dataset import (
    ROOT,
    AUDIT,
    LABELS,
    read_official_splits,
    validate_normalization,
)

from scripts.fit_ipd_pca import sha256_file


SOURCE_DIR = Path(r"D:\DeepLearning_AMI\m2_compact_592")
OUTPUT_DIR = Path(r"C:\DeepLearning_AMI\logmel_80")

SOURCE_DIM = 592
OUTPUT_DIM = 80

EXPECTED_VALID = {
    "train": 12147428,
    "development": 1920947,
    "test": 2270411,
}


def require(condition, message):

    if not condition:

        raise ValueError(message)


def validate_alignment(source, label_path, meeting):

    with np.load(label_path, allow_pickle=False) as data:

        labels = data["labels"]
        mask = data["valid_mask"]
        times = data["frame_times"]

    n = len(labels)

    require(
        n > 0,
        f"{meeting}: empty recording",
    )

    require(
        source.shape == (n, SOURCE_DIM),
        f"{meeting}: incorrect source dimensions {source.shape}",
    )

    require(
        source.dtype == np.float32,
        f"{meeting}: expected float32 source",
    )

    require(
        labels.shape == (n,)
        and mask.shape == (n,),
        f"{meeting}: invalid labels or masks",
    )

    require(
        np.isin(mask, [0, 1]).all(),
        f"{meeting}: nonbinary validity mask",
    )

    expected_times = (
        np.arange(n, dtype=np.float64) + 0.5
    ) * 0.01

    require(
        times.shape == (n,)
        and np.allclose(
            times,
            expected_times,
            rtol=0,
            atol=1e-9,
        ),
        f"{meeting}: frame timestamp mismatch",
    )

    mask = mask.astype(bool)

    require(
        np.isin(labels[mask], [0, 1, 2]).all(),
        f"{meeting}: invalid class label",
    )

    return n, int(mask.sum())


def validate_output(source, output, frames, chunk_frames):

    require(
        output.shape == (frames, OUTPUT_DIM),
        "Output shape mismatch",
    )

    require(
        output.dtype == np.float32,
        "Output dtype mismatch",
    )

    for start in range(0, frames, chunk_frames):

        end = min(start + chunk_frames, frames)

        original = source[start:end, :OUTPUT_DIM]
        copied = output[start:end]

        require(
            np.isfinite(original).all(),
            f"Nonfinite source features at frame {start}",
        )

        require(
            np.isfinite(copied).all(),
            f"Nonfinite output features at frame {start}",
        )

        require(
            np.array_equal(original, copied),
            f"Log-Mel values changed at frame {start}",
        )


def prepare_meeting(
    meeting,
    split,
    source_dir,
    output_dir,
    label_dir,
    chunk_frames,
):

    started = time.perf_counter()

    source_path = (
        source_dir / f"{meeting}_m2_592.npy"
    )

    output_path = (
        output_dir / f"{meeting}_logmel_80.npy"
    )

    label_path = (
        label_dir / f"{meeting}_frame_labels.npz"
    )

    source = np.load(
        source_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    frames, valid_frames = validate_alignment(
        source,
        label_path,
        meeting,
    )

    if output_path.exists():

        output = np.load(
            output_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        try:

            validate_output(
                source,
                output,
                frames,
                chunk_frames,
            )

        finally:

            del output

        status = "validated_existing"

    else:

        # Use a unique temporary file in the same directory.
        fd, temporary_name = tempfile.mkstemp(
            prefix=f"{meeting}_",
            suffix=".partial.npy",
            dir=output_dir,
        )

        os.close(fd)

        temporary_path = Path(temporary_name)

        try:

            output = np.lib.format.open_memmap(
                temporary_path,
                mode="w+",
                dtype=np.float32,
                shape=(frames, OUTPUT_DIM),
            )

            try:

                for start in range(
                    0, frames, chunk_frames
                ):

                    end = min(
                        start + chunk_frames,
                        frames,
                    )

                    block = source[
                        start:end, :OUTPUT_DIM
                    ]

                    require(
                        np.isfinite(block).all(),
                        f"{meeting}: nonfinite features",
                    )

                    output[start:end] = block

                    del block

                output.flush()

                validate_output(
                    source,
                    output,
                    frames,
                    chunk_frames,
                )

            finally:

                del output

            if output_path.exists():

                raise FileExistsError(output_path)

            # On Windows, rename refuses to overwrite an existing
            # destination.
            temporary_path.rename(output_path)

        finally:

            if temporary_path.exists():

                temporary_path.unlink()

        status = "extracted"

    del source

    return {
        "meeting": meeting,
        "split": split,
        "status": status,
        "frames": frames,
        "valid_frames": valid_frames,
        "dimensions": OUTPUT_DIM,
        "dtype": "float32",
        "exact_match": True,
        "output_sha256": sha256_file(output_path),
        "label_sha256": sha256_file(label_path),
        "bytes": output_path.stat().st_size,
        "seconds": time.perf_counter() - started,
        "error": "",
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source-dir",
        type=Path,
        default=SOURCE_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=AUDIT,
    )

    parser.add_argument(
        "--label-dir",
        type=Path,
        default=LABELS,
    )

    parser.add_argument(
        "--chunk-frames",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--meeting",
        default=None,
    )

    args = parser.parse_args()

    if args.chunk_frames < 1:

        parser.error("Chunk size must be positive")

    splits = read_official_splits(
        args.audit_dir
    )

    validate_normalization(
        "logmel",
        args.audit_dir,
    )

    selected = [
        (meeting, split)
        for split, meetings in splits.items()
        for meeting in meetings
        if args.meeting is None
        or meeting == args.meeting
    ]

    require(
        bool(selected),
        "No matching meetings",
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.audit_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        args.audit_dir
        / f"m2_pca_logmel_audit_{time.time_ns()}.csv"
    )

    fields = [
        "meeting",
        "split",
        "status",
        "frames",
        "valid_frames",
        "dimensions",
        "dtype",
        "exact_match",
        "output_sha256",
        "label_sha256",
        "bytes",
        "seconds",
        "error",
    ]

    rows = []
    started = time.perf_counter()

    print("=" * 65)
    print("M2-PCA LOG-MEL PREPARATION")
    print("=" * 65)
    print("Source:", args.source_dir)
    print("Destination:", args.output_dir)
    print("Meetings:", len(selected))
    print("Source dimensions:", SOURCE_DIM)
    print("Output dimensions:", OUTPUT_DIM)
    print("Chunk frames:", args.chunk_frames)

    with report_path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as report:

        writer = csv.DictWriter(
            report,
            fieldnames=fields,
        )

        writer.writeheader()

        for index, (meeting, split) in enumerate(
            selected,
            start=1,
        ):

            try:

                row = prepare_meeting(
                    meeting,
                    split,
                    args.source_dir,
                    args.output_dir,
                    args.label_dir,
                    args.chunk_frames,
                )

                print(
                    f"[{index:02d}/{len(selected):02d}] "
                    f"{split} | {meeting} | "
                    f"{row['status'].upper()} | "
                    f"{row['frames']:,} frames | "
                    f"{row['seconds']:.2f} s",
                    flush=True,
                )

            except Exception as error:

                row = {
                    "meeting": meeting,
                    "split": split,
                    "status": "failed",
                    "exact_match": False,
                    "error": str(error),
                }

                print(
                    f"[{index:02d}/{len(selected):02d}] "
                    f"{meeting}: FAILED: {error}",
                    flush=True,
                )

            writer.writerow(row)
            report.flush()
            rows.append(row)

    successful = [
        row for row in rows
        if row["status"] != "failed"
    ]

    failed = len(rows) - len(successful)

    total_frames = sum(
        row["frames"] for row in successful
    )

    total_bytes = sum(
        row["bytes"] for row in successful
    )

    print("\n" + "=" * 65)
    print("LOG-MEL PREPARATION SUMMARY")
    print("=" * 65)
    print(f"Completed: {len(successful)}/{len(selected)}")
    print("Failed:", failed)
    print(f"Total frames: {total_frames:,}")
    print(
        f"Output size: "
        f"{total_bytes / 1024**3:.3f} GiB"
    )

    valid_counts = {}

    for split in splits:

        partition = [
            row for row in successful
            if row["split"] == split
        ]

        valid = sum(
            row["valid_frames"] for row in partition
        )

        valid_counts[split] = valid

        print(
            f"{split}: {len(partition)} meetings | "
            f"{valid:,} valid frames"
        )

    print(
        f"Runtime: "
        f"{(time.perf_counter() - started) / 60:.2f} minutes"
    )

    print("Report:", report_path)

    if failed:

        raise SystemExit("LOG-MEL PREPARATION FAILED")

    if args.meeting is None:

        require(
            len(successful) == 96,
            "Incomplete meeting coverage",
        )

        require(
            total_frames == 16984571,
            "Unexpected total frame count",
        )

        require(
            valid_counts == EXPECTED_VALID,
            "Unexpected valid-frame counts",
        )

    print("LOG-MEL PREPARATION AUDIT PASSED")


if __name__ == "__main__":

    main()
