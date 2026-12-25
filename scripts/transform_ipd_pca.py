"""Transform all-pair AMI IPD features using training-fitted PCA."""

import argparse
import csv
import json
import shutil
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from threadpoolctl import threadpool_limits

from scripts.all_pairs_dataset import (
    read_official_splits,
    IPD_DIR,
    LABELS,
    AUDIT,
)

from scripts.fit_ipd_pca import (
    ALIGNMENT_AUDIT,
    MODEL_DIR,
    INPUT_DIM,
    OUTPUT_DIM,
    require,
    sha256_file,
    load_valid_indices,
    validate_ipd_metadata,
    project_ipd,
    verify_bundle,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL = (
    MODEL_DIR / "ipd_pca_512_seed42_n100000"
)

DEFAULT_OUTPUT = Path(
    r"C:\DeepLearning_AMI\ipd_pca_512"
)

REFERENCE_REPORT = (
    ROOT / "docs/results/ipd_pca_512_fit_report.json"
)

EXPECTED_VALID = {
    "train": 12_147_428,
    "development": 1_920_947,
    "test": 2_270_411,
}

FIELDS = [
    "split",
    "meeting",
    "frames",
    "valid_frames",
    "input_dimensions",
    "output_dimensions",
    "status",
    "size_gib",
    "seconds",
    "max_projection_error",
    "pca_sha256",
    "output_sha256",
    "message",
]


def utc_now():

    return datetime.now(timezone.utc).isoformat()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def write_json(path, data):

    with Path(path).open("x", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=2,
            allow_nan=False,
        )


def close_memmap(array):

    if isinstance(array, np.memmap):

        array._mmap.close()


def read_alignment_audit(
    splits,
    audit_path,
    expected_valid=EXPECTED_VALID,
):

    with Path(audit_path).open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    expected_keys = {
        (split, meeting)
        for split, meetings in splits.items()
        for meeting in meetings
    }

    actual_keys = {
        (row["split"], row["meeting"])
        for row in rows
    }

    require(
        len(rows) == len(actual_keys)
        and actual_keys == expected_keys,
        "Alignment audit and official splits differ",
    )

    by_key = {
        (row["split"], row["meeting"]): row
        for row in rows
    }

    ordered = []

    for split, meetings in splits.items():

        total_valid = 0

        for meeting in meetings:

            row = by_key[(split, meeting)]

            require(
                row["status"] == "PASS",
                f"{meeting}: alignment audit failed",
            )

            frames = int(row["frames"])
            valid = int(row["valid_frames"])

            require(
                0 < valid <= frames,
                f"{meeting}: invalid frame counts",
            )

            total_valid += valid

            ordered.append({
                "split": split,
                "meeting": meeting,
                "frames": frames,
                "valid_frames": valid,
            })

        require(
            total_valid == expected_valid[split],
            f"{split}: valid-frame total mismatch",
        )

    return ordered


def load_pca(
    model_dir,
    reference_report,
    audit_dir,
    alignment_audit,
    splits,
):

    model_dir = Path(model_dir)

    # Reuse the original fitting-stage bundle validation.
    verify_bundle(model_dir)

    report = read_json(model_dir / "report.json")
    reference = read_json(reference_report)

    require(
        report == reference,
        "Local PCA report differs from committed fitting report",
    )

    require(
        report["input_dimensions"] == INPUT_DIM
        and report["output_dimensions"] == OUTPUT_DIM
        and report["whiten"] is False,
        "Unexpected PCA configuration",
    )

    require(
        report["development_frames_used"] == 0
        and report["test_frames_used"] == 0,
        "PCA was not fitted exclusively on training data",
    )

    require(
        set(report["train_meetings"])
        == set(splits["train"]),
        "PCA training meeting mismatch",
    )

    require(
        sha256_file(alignment_audit)
        == report["alignment_audit_sha256"],
        "Alignment audit SHA256 mismatch",
    )

    for split in splits:

        split_file = (
            Path(audit_dir) / f"{split}_meetings.txt"
        )

        require(
            sha256_file(split_file)
            == report["split_file_sha256"][split],
            f"{split}: split file SHA256 mismatch",
        )

    parameter_path = model_dir / "pca_parameters.npz"

    digest = sha256_file(parameter_path)

    require(
        digest
        == reference["artifact_sha256"]["pca_parameters.npz"],
        "PCA parameter SHA256 mismatch",
    )

    with np.load(
        parameter_path,
        allow_pickle=False,
    ) as data:

        mean = data["mean"]
        components = data["components"]

    require(
        mean.shape == (INPUT_DIM,)
        and components.shape == (OUTPUT_DIM, INPUT_DIM),
        "PCA parameter shape mismatch",
    )

    return mean, components, digest, report


def check_training_provenance(
    meeting,
    ipd_path,
    label_path,
    metadata_path,
    provenance,
):

    if meeting not in provenance:
        return

    saved = provenance[meeting]
    stat = ipd_path.stat()

    require(
        stat.st_size == saved["input_file_bytes"]
        and stat.st_mtime_ns == saved["input_file_mtime_ns"],
        f"{meeting}: fitting input file has changed",
    )

    require(
        sha256_file(metadata_path)
        == saved["metadata_sha256"],
        f"{meeting}: fitting metadata has changed",
    )

    require(
        sha256_file(label_path)
        == saved["label_sha256"],
        f"{meeting}: fitting labels have changed",
    )


def source_signature(
    input_path,
    label_path,
    metadata_path,
):

    stat = Path(input_path).stat()

    return {
        "input_file_bytes": stat.st_size,
        "input_file_mtime_ns": stat.st_mtime_ns,
        "label_sha256": sha256_file(label_path),
        "metadata_sha256": sha256_file(metadata_path),
    }


def validate_source_array(x, frames, input_dim):

    require(
        x.shape == (frames, input_dim),
        f"Input feature shape mismatch: {x.shape}",
    )

    require(
        x.dtype == np.float32,
        "Input features must be float32",
    )


def validate_source_block(block):

    require(
        np.isfinite(block).all(),
        "Non-finite input IPD value",
    )

    require(
        float(np.abs(block).max()) <= 1.00001,
        "Input IPD outside cosine/sine range",
    )


def transform_array(
    input_path,
    output_path,
    frames,
    mean,
    components,
    chunk_frames=2048,
):

    """Write a new PCA array without loading a full meeting."""

    input_path = Path(input_path)
    output_path = Path(output_path)

    require(
        frames > 0 and chunk_frames > 0,
        "Invalid frame count or chunk size",
    )

    require(
        not output_path.exists(),
        f"Refusing to overwrite: {output_path}",
    )

    input_dim = len(mean)
    output_dim = components.shape[0]

    require(
        mean.shape == (input_dim,)
        and components.shape == (output_dim, input_dim)
        and mean.dtype == np.float32
        and components.dtype == np.float32
        and np.isfinite(mean).all()
        and np.isfinite(components).all(),
        "Invalid PCA parameters",
    )

    x = np.load(
        input_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    y = None

    try:

        validate_source_array(x, frames, input_dim)

        y = np.lib.format.open_memmap(
            output_path,
            mode="w+",
            dtype=np.float32,
            shape=(frames, output_dim),
        )

        for start in range(0, frames, chunk_frames):

            end = min(start + chunk_frames, frames)

            block = x[start:end]

            validate_source_block(block)

            projected = project_ipd(
                block,
                mean,
                components,
            )

            require(
                projected.shape == (
                    end - start,
                    output_dim,
                )
                and projected.dtype == np.float32
                and np.isfinite(projected).all(),
                "Invalid PCA projection",
            )

            y[start:end] = projected

            del block, projected

        y.flush()

    finally:

        if y is not None:
            close_memmap(y)

        close_memmap(x)


def validate_transformed_array(
    input_path,
    output_path,
    frames,
    mean,
    components,
    chunk_frames=2048,
):

    """Full output finite scan and sampled projection checks."""

    require(
        frames > 0 and chunk_frames > 0,
        "Invalid validation configuration",
    )

    x = np.load(
        input_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    y = None

    try:

        y = np.load(
            output_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        validate_source_array(x, frames, len(mean))

        require(
            y.shape == (frames, components.shape[0]),
            f"Output feature shape mismatch: {y.shape}",
        )

        require(
            y.dtype == np.float32,
            "Output features must be float32",
        )

        # PCA features are not restricted to [-1, 1].
        for start in range(0, frames, chunk_frames):

            end = min(start + chunk_frames, frames)

            require(
                np.isfinite(y[start:end]).all(),
                "Non-finite compressed feature",
            )

        # Check beginning, middle, end and chunk boundary.
        starts = {
            0,
            max(0, frames // 2 - 32),
            max(0, frames - 64),
            max(0, min(frames - 1, chunk_frames - 32)),
        }

        max_error = 0.0

        for start in sorted(starts):

            end = min(start + 64, frames)

            expected = project_ipd(
                x[start:end],
                mean,
                components,
            )

            actual = y[start:end]

            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-4,
                atol=2e-5,
            )

            error = float(
                np.abs(actual - expected).max()
            )

            max_error = max(max_error, error)

            del expected, actual

        return max_error

    finally:

        if y is not None:
            close_memmap(y)

        close_memmap(x)


def publish_file(source, destination):

    """Publish without replacing an existing final file."""

    source = Path(source)
    destination = Path(destination)

    require(
        not destination.exists(),
        f"Refusing to overwrite: {destination}",
    )

    # Hard-link publication is atomic and refuses an existing
    # destination. Both paths are on the same filesystem.
    destination.hardlink_to(source)


def process_meeting(
    row,
    input_path,
    output_dir,
    mean,
    components,
    pca_hash,
    signature,
    chunk_frames=2048,
):

    meeting = row["meeting"]
    frames = row["frames"]

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    output_dim = components.shape[0]

    stem = f"{meeting}_ipd_pca_{output_dim}"

    final_array = output_dir / f"{stem}.npy"
    final_metadata = output_dir / f"{stem}.json"

    # A dedicated staging directory owns incomplete artifacts.
    staging = output_dir / f".{stem}.work"

    staged_array = staging / final_array.name
    staged_metadata = staging / final_metadata.name

    expected_metadata = {
        "meeting": meeting,
        "split": row["split"],
        "n_frames": frames,
        "valid_frames": row["valid_frames"],
        "input_dimensions": len(mean),
        "n_features": output_dim,
        "dtype": "float32",
        "sample_rate": 16000,
        "hop_samples": 160,
        "frame_step_seconds": 0.01,
        "frame_alignment": "original_frame_order",
        "transformation": "centered_pca",
        "whiten": False,
        "pca_sha256": pca_hash,
        "source_signature": signature,
        "complete_meeting": True,
    }

    started = time.perf_counter()

    # Recover a publication interrupted between the array
    # and metadata publication steps.
    if final_array.exists() and not final_metadata.exists():

        require(
            staged_array.exists()
            and staged_metadata.exists(),
            f"{meeting}: orphan final array; inspect manually",
        )

        require(
            final_array.samefile(staged_array),
            f"{meeting}: final array is not owned by staging",
        )

        staged = read_json(staged_metadata)

        for key, value in expected_metadata.items():

            require(
                staged.get(key) == value,
                f"{meeting}: recovery metadata mismatch: {key}",
            )

        require(
            sha256_file(final_array)
            == staged["output_sha256"],
            f"{meeting}: recovery checksum mismatch",
        )

        validate_transformed_array(
            input_path,
            final_array,
            frames,
            mean,
            components,
            chunk_frames,
        )

        publish_file(staged_metadata, final_metadata)

    # Never overwrite completed outputs.
    if final_array.exists() or final_metadata.exists():

        require(
            final_array.exists()
            and final_metadata.exists(),
            f"{meeting}: incomplete final output pair",
        )

        metadata = read_json(final_metadata)

        for key, value in expected_metadata.items():

            require(
                metadata.get(key) == value,
                f"{meeting}: existing metadata mismatch: {key}",
            )

        digest = sha256_file(final_array)

        require(
            digest == metadata["output_sha256"],
            f"{meeting}: existing output SHA256 mismatch",
        )

        max_error = validate_transformed_array(
            input_path,
            final_array,
            frames,
            mean,
            components,
            chunk_frames,
        )

        if staging.exists():
            shutil.rmtree(staging)

        status = "validated_existing"

    else:

        # Restart an interrupted meeting from its first frame.
        # Completed meetings are not recomputed.
        if staging.exists():
            shutil.rmtree(staging)

        required_bytes = (
            frames * output_dim * 4
            + 1024**3
        )

        require(
            shutil.disk_usage(output_dir).free
            >= required_bytes,
            f"{meeting}: insufficient free disk space",
        )

        staging.mkdir(exist_ok=False)

        transform_array(
            input_path,
            staged_array,
            frames,
            mean,
            components,
            chunk_frames,
        )

        max_error = validate_transformed_array(
            input_path,
            staged_array,
            frames,
            mean,
            components,
            chunk_frames,
        )

        digest = sha256_file(staged_array)

        metadata = {
            **expected_metadata,
            "created_at": utc_now(),
            "chunk_frames": chunk_frames,
            "output_sha256": digest,
            "max_projection_error": max_error,
        }

        write_json(staged_metadata, metadata)

        publish_file(staged_array, final_array)
        publish_file(staged_metadata, final_metadata)

        shutil.rmtree(staging)

        status = "transformed"

    return {
        **row,
        "input_dimensions": len(mean),
        "output_dimensions": output_dim,
        "status": status,
        "size_gib": final_array.stat().st_size / 1024**3,
        "seconds": time.perf_counter() - started,
        "max_projection_error": max_error,
        "pca_sha256": pca_hash,
        "output_sha256": digest,
        "message": "",
    }


def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--ipd-dir", type=Path, default=IPD_DIR
    )

    parser.add_argument(
        "--label-dir", type=Path, default=LABELS
    )

    parser.add_argument(
        "--audit-dir", type=Path, default=AUDIT
    )

    parser.add_argument(
        "--alignment-audit",
        type=Path,
        default=ALIGNMENT_AUDIT,
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--reference-report",
        type=Path,
        default=REFERENCE_REPORT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--chunk-frames",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--meeting",
        default=None,
        help="Transform one complete meeting only",
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing outputs without transforming",
    )

    args = parser.parse_args()

    if args.chunk_frames < 1 or args.cpu_threads < 1:

        parser.error(
            "Chunk size and CPU threads must be positive"
        )

    started = time.perf_counter()

    splits = read_official_splits(args.audit_dir)

    rows = read_alignment_audit(
        splits,
        args.alignment_audit,
    )

    if args.meeting is not None:

        rows = [
            row for row in rows
            if row["meeting"] == args.meeting
        ]

        require(
            len(rows) == 1,
            "Requested meeting not in official splits",
        )

    output_dir = args.output_dir.resolve()

    require(
        output_dir != args.ipd_dir.resolve(),
        "Input and output directories must differ",
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = args.report

    if report_path is None:

        report_path = (
            args.audit_dir
            / f"ipd_pca_512_transform_audit_{time.time_ns()}.csv"
        )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    require(
        not report_path.exists(),
        "Audit report already exists",
    )

    with threadpool_limits(limits=args.cpu_threads):

        mean, components, pca_hash, fit_report = load_pca(
            args.model_dir,
            args.reference_report,
            args.audit_dir,
            args.alignment_audit,
            splits,
        )

        provenance = {
            row["meeting"]: row
            for row in fit_report["meeting_provenance"]
        }

        print("\n" + "=" * 65)
        print("ALL-PAIR IPD PCA TRANSFORMATION")
        print("=" * 65)

        print("Meetings:", len(rows))
        print("Input dimensions:", INPUT_DIM)
        print("Output dimensions:", OUTPUT_DIM)
        print("Chunk frames:", args.chunk_frames)
        print("CPU threads:", args.cpu_threads)
        print("PCA SHA256:", pca_hash)
        print("Output directory:", output_dir)
        print("Audit report:", report_path, flush=True)

        completed = []
        failed = 0

        with report_path.open(
            "x",
            encoding="utf-8",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=FIELDS,
            )

            writer.writeheader()
            file.flush()

            for index, row in enumerate(rows, start=1):

                meeting = row["meeting"]
                meeting_started = time.perf_counter()

                try:

                    input_path = (
                        args.ipd_dir
                        / f"{meeting}_ipd_3584.npy"
                    )

                    label_path = (
                        args.label_dir
                        / f"{meeting}_frame_labels.npz"
                    )

                    metadata_path = validate_ipd_metadata(
                        input_path,
                        meeting,
                        row["frames"],
                    )

                    load_valid_indices(
                        label_path,
                        row["frames"],
                        row["valid_frames"],
                    )

                    check_training_provenance(
                        meeting,
                        input_path,
                        label_path,
                        metadata_path,
                        provenance,
                    )

                    signature = source_signature(
                        input_path,
                        label_path,
                        metadata_path,
                    )

                    if args.verify_only:

                        require(
                            (
                                output_dir
                                / f"{meeting}_ipd_pca_512.npy"
                            ).exists()
                            and (
                                output_dir
                                / f"{meeting}_ipd_pca_512.json"
                            ).exists(),
                            f"{meeting}: completed output missing",
                        )

                    result = process_meeting(
                        row,
                        input_path,
                        output_dir,
                        mean,
                        components,
                        pca_hash,
                        signature,
                        args.chunk_frames,
                    )

                    completed.append(result)

                    print(
                        f"[{index:02d}/{len(rows):02d}] "
                        f"{row['split']} | {meeting} | "
                        f"{result['status'].upper()} | "
                        f"{row['frames']:,} frames | "
                        f"{result['size_gib']:.3f} GiB | "
                        f"{result['seconds']:.2f} s",
                        flush=True,
                    )

                except Exception as error:

                    failed += 1

                    result = {
                        **row,
                        "input_dimensions": INPUT_DIM,
                        "output_dimensions": OUTPUT_DIM,
                        "status": "failed",
                        "seconds": (
                            time.perf_counter()
                            - meeting_started
                        ),
                        "pca_sha256": pca_hash,
                        "message": str(error),
                    }

                    print(
                        f"[{index:02d}/{len(rows):02d}] "
                        f"{meeting}: FAILED: {error}",
                        flush=True,
                    )

                writer.writerow(result)
                file.flush()

        elapsed = time.perf_counter() - started

        total_frames = sum(
            row["frames"] for row in completed
        )

        total_valid = sum(
            row["valid_frames"] for row in completed
        )

        total_size = sum(
            row["size_gib"] for row in completed
        )

        print("\n" + "=" * 65)
        print("TRANSFORMATION SUMMARY")
        print("=" * 65)

        print(f"Completed: {len(completed)}/{len(rows)}")
        print("Failed:", failed)
        print(f"Total frames: {total_frames:,}")
        print(f"Valid frames: {total_valid:,}")
        print(f"Output size: {total_size:.3f} GiB")
        print(f"Runtime: {elapsed / 60:.2f} minutes")

        for split in splits:

            selected = [
                row for row in completed
                if row["split"] == split
            ]

            if selected:

                valid = sum(
                    row["valid_frames"]
                    for row in selected
                )

                print(
                    f"{split}: {len(selected)} meetings | "
                    f"{valid:,} valid frames"
                )

        print("Report:", report_path)

        if failed or len(completed) != len(rows):

            raise SystemExit(
                "PCA TRANSFORMATION AUDIT FAILED"
            )

        print("PCA TRANSFORMATION AUDIT PASSED")


if __name__ == "__main__":
    main()
