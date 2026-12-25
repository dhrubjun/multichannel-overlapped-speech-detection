"""Fit training-only PCA on all-pair AMI IPD features."""

import argparse
import csv
import hashlib
import json
import platform
import time

from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import sklearn

from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from scripts.all_pairs_dataset import (
    read_official_splits,
    IPD_DIR,
    LABELS,
    AUDIT,
)


ROOT = Path(__file__).resolve().parents[1]

ALIGNMENT_AUDIT = (
    ROOT / "docs/results/all_pairs_alignment_audit.csv"
)

MODEL_DIR = Path(r"C:\DeepLearning_AMI\pca_models")

INPUT_DIM = 3584
OUTPUT_DIM = 512
SAMPLE_COUNT = 100_000
SEED = 42

EXPECTED_TRAIN_VALID = 12_147_428

POWER_ITERATIONS = 4
OVERSAMPLES = 32

VARIANCE_DIMENSIONS = (64, 128, 256, 512)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def utc_now():

    return datetime.now(timezone.utc).isoformat()


def reserve_output(directory):

    directory = Path(directory)

    # Refuse to overwrite complete or interrupted fitting runs.
    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    return directory


def save_npz_atomic(path, **arrays):

    path = Path(path)
    temporary = path.with_suffix(".npz.tmp")

    with temporary.open("xb") as file:
        np.savez(file, **arrays)

    temporary.replace(path)


def save_json_atomic(path, data):

    path = Path(path)
    temporary = path.with_suffix(".json.tmp")

    with temporary.open("x", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=2,
            allow_nan=False,
        )

    temporary.replace(path)


def read_training_audit(
    splits,
    audit_path,
    expected_valid=EXPECTED_TRAIN_VALID,
):

    """Return audited rows for training meetings only."""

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

    training = []

    for meeting in sorted(splits["train"]):

        row = by_key[("train", meeting)]

        require(
            row["status"] == "PASS",
            f"{meeting}: alignment audit did not pass",
        )

        frames = int(row["frames"])
        valid_frames = int(row["valid_frames"])

        require(
            0 < valid_frames <= frames,
            f"{meeting}: invalid audited frame count",
        )

        training.append({
            "meeting": meeting,
            "frames": frames,
            "valid_frames": valid_frames,
        })

    total_valid = sum(
        row["valid_frames"]
        for row in training
    )

    require(
        total_valid == expected_valid,
        f"Expected {expected_valid:,} valid training frames, "
        f"found {total_valid:,}",
    )

    return training


def allocate_samples(valid_counts, sample_count):

    """Exact proportional allocation using largest remainders."""

    counts = np.asarray(
        valid_counts,
        dtype=np.int64,
    )

    require(
        counts.ndim == 1
        and len(counts) > 0
        and np.all(counts > 0),
        "Invalid meeting valid-frame counts",
    )

    total = int(counts.sum())

    require(
        0 < sample_count <= total,
        "Invalid requested sample count",
    )

    # Integer arithmetic avoids floating-point rounding errors.
    numerators = counts * sample_count

    quotas = numerators // total
    remainders = numerators % total

    remaining = sample_count - int(quotas.sum())

    # Stable sorting resolves equal remainders deterministically.
    order = np.argsort(
        -remainders,
        kind="stable",
    )

    quotas[order[:remaining]] += 1

    require(
        int(quotas.sum()) == sample_count,
        "Sample allocation total mismatch",
    )

    require(
        np.all(quotas <= counts),
        "Allocation exceeds available frames",
    )

    require(
        np.all(quotas > 0),
        "At least one training meeting has no sampled frames",
    )

    return quotas


def load_valid_indices(
    label_path,
    expected_frames,
    expected_valid,
):

    with np.load(
        label_path,
        allow_pickle=False,
    ) as data:

        labels = data["labels"]
        mask = data["valid_mask"]
        times = data["frame_times"]

    n = expected_frames

    require(
        labels.shape == mask.shape == times.shape == (n,),
        f"{label_path.name}: label or frame shape mismatch",
    )

    require(
        np.isin(mask, [False, True]).all(),
        f"{label_path.name}: invalid validity mask",
    )

    mask = mask.astype(bool)

    require(
        np.isin(labels[mask], [0, 1, 2]).all(),
        f"{label_path.name}: invalid class label",
    )

    expected_times = (
        np.arange(n, dtype=np.float64) + 0.5
    ) * 0.01

    require(
        np.allclose(
            times,
            expected_times,
            rtol=0,
            atol=1e-9,
        ),
        f"{label_path.name}: timestamp mismatch",
    )

    indices = np.flatnonzero(mask)

    require(
        len(indices) == expected_valid,
        f"{label_path.name}: valid-frame count mismatch",
    )

    return indices


def sample_frame_indices(valid_indices, count, rng):

    """Sample valid frame indices without replacement."""

    require(
        0 < count <= len(valid_indices),
        "Invalid per-meeting sample count",
    )

    selected = rng.choice(
        valid_indices,
        size=count,
        replace=False,
    )

    return np.sort(selected)


def validate_ipd_metadata(path, meeting, expected_frames):

    metadata_path = path.with_suffix(".json")

    require(
        not path.with_suffix(".partial.npy").exists(),
        f"{meeting}: partial extraction file exists",
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    expected = {
        "meeting": meeting,
        "n_frames": expected_frames,
        "n_features": INPUT_DIM,
        "dtype": "float32",
        "sample_rate": 16000,
        "window_samples": 400,
        "hop_samples": 160,
        "n_fft": 512,
        "microphone_pairs": [
            list(pair)
            for pair in combinations(range(1, 9), 2)
        ],
        "fft_bin_indices": np.linspace(
            0, 256, 64, dtype=np.int64
        ).tolist(),
        "ipd_components": ["cos", "sin"],
        "mask_threshold_db": -30.0,
        "feature_order": "pair, frequency_bin, component",
        "legacy_comparison_passed": True,
        "complete_meeting": True,
        "smoke_test": False,
    }

    for key, value in expected.items():

        require(
            metadata.get(key) == value,
            f"{meeting}: IPD metadata mismatch: {key}",
        )

    return metadata_path


def read_selected_rows(
    path,
    indices,
    destination,
    expected_frames,
    input_dim,
    chunk_frames=256,
):

    """Load sorted sampled rows without loading a full meeting."""

    require(
        chunk_frames > 0,
        "Invalid read chunk size",
    )

    require(
        destination.shape == (len(indices), input_dim)
        and destination.dtype == np.float32,
        "Invalid sampling destination",
    )

    require(
        len(indices) > 0
        and indices[0] >= 0
        and indices[-1] < expected_frames
        and np.all(np.diff(indices) > 0),
        "Frame indices must be sorted, unique and in range",
    )

    x = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )

    try:

        require(
            x.shape == (expected_frames, input_dim),
            f"{path.name}: shape mismatch: {x.shape}",
        )

        require(
            x.dtype == np.float32,
            f"{path.name}: expected float32",
        )

        for start in range(0, len(indices), chunk_frames):

            end = min(
                start + chunk_frames,
                len(indices),
            )

            block = x[indices[start:end]]

            require(
                np.isfinite(block).all(),
                f"{path.name}: non-finite sampled feature",
            )

            require(
                float(np.abs(block).max()) <= 1.00001,
                f"{path.name}: IPD outside cosine/sine range",
            )

            destination[start:end] = block

    finally:

        del x


def collect_training_samples(
    training,
    ipd_dir,
    label_dir,
    sample_count,
    seed,
    chunk_frames,
):

    """Collect proportional samples from training meetings only."""

    counts = [
        row["valid_frames"]
        for row in training
    ]

    quotas = allocate_samples(
        counts,
        sample_count,
    )

    rng = np.random.default_rng(seed)

    # Approximately 1.34 GiB for 100,000 x 3,584 float32.
    samples = np.empty(
        (sample_count, INPUT_DIM),
        dtype=np.float32,
    )

    sampled_meeting_indices = np.empty(
        sample_count,
        dtype=np.int32,
    )

    sampled_frame_indices = np.empty(
        sample_count,
        dtype=np.int64,
    )

    provenance = []

    offset = 0

    for meeting_index, row in enumerate(training):

        started = time.perf_counter()

        meeting = row["meeting"]
        frames = row["frames"]
        valid_count = row["valid_frames"]

        quota = int(quotas[meeting_index])

        label_path = (
            label_dir / f"{meeting}_frame_labels.npz"
        )

        ipd_path = (
            ipd_dir / f"{meeting}_ipd_3584.npy"
        )

        metadata_path = validate_ipd_metadata(
            ipd_path,
            meeting,
            frames,
        )

        valid_indices = load_valid_indices(
            label_path,
            frames,
            valid_count,
        )

        selected = sample_frame_indices(
            valid_indices,
            quota,
            rng,
        )

        end = offset + quota

        read_selected_rows(
            ipd_path,
            selected,
            samples[offset:end],
            expected_frames=frames,
            input_dim=INPUT_DIM,
            chunk_frames=chunk_frames,
        )

        sampled_meeting_indices[offset:end] = meeting_index
        sampled_frame_indices[offset:end] = selected

        feature_stat = ipd_path.stat()

        provenance.append({
            "meeting": meeting,
            "split": "train",
            "frames": frames,
            "valid_frames": valid_count,
            "sampled_frames": quota,
            "sample_fraction": quota / valid_count,
            "sample_start": offset,
            "sample_end_exclusive": end,
            "input_file": str(ipd_path.resolve()),
            "input_file_bytes": feature_stat.st_size,
            "input_file_mtime_ns": feature_stat.st_mtime_ns,
            "metadata_sha256": sha256_file(metadata_path),
            "label_sha256": sha256_file(label_path),
        })

        offset = end

        elapsed = time.perf_counter() - started

        print(
            f"[{meeting_index + 1:02d}/{len(training):02d}] "
            f"{meeting} | "
            f"Valid: {valid_count:,} | "
            f"Sampled: {quota:,} | "
            f"Total: {offset:,}/{sample_count:,} | "
            f"{elapsed:.2f} s",
            flush=True,
        )

        del valid_indices, selected

    require(
        offset == sample_count,
        "Incomplete PCA fitting sample",
    )

    return (
        samples,
        sampled_meeting_indices,
        sampled_frame_indices,
        provenance,
    )


def validate_pca_arrays(
    mean,
    components,
    explained_variance,
    explained_variance_ratio,
    singular_values,
):

    n_components, input_dim = components.shape

    require(
        mean.shape == (input_dim,),
        "PCA mean shape mismatch",
    )

    require(
        explained_variance.shape
        == explained_variance_ratio.shape
        == singular_values.shape
        == (n_components,),
        "PCA variance or singular-value shape mismatch",
    )

    for name, array in (
        ("mean", mean),
        ("components", components),
        ("explained_variance", explained_variance),
        ("explained_variance_ratio", explained_variance_ratio),
        ("singular_values", singular_values),
    ):

        require(
            array.dtype == np.float32,
            f"{name}: expected float32",
        )

        require(
            np.isfinite(array).all(),
            f"{name}: non-finite value",
        )

    require(
        np.all(explained_variance >= 0)
        and np.all(explained_variance_ratio >= 0)
        and np.all(singular_values >= 0),
        "Negative PCA variance or singular value",
    )

    ratio_sum = float(
        explained_variance_ratio.sum(dtype=np.float64)
    )

    require(
        0 < ratio_sum <= 1.00001,
        "Invalid cumulative explained variance",
    )

    gram = components @ components.T

    identity = np.eye(
        n_components,
        dtype=np.float32,
    )

    orthogonality_error = float(
        np.abs(gram - identity).max()
    )

    require(
        orthogonality_error <= 2e-4,
        "PCA components are not sufficiently orthonormal",
    )

    return orthogonality_error


def project_ipd(x, mean, components):

    """Apply the saved, non-whitened PCA transformation."""

    return (x - mean) @ components.T


def fit_pca(samples, n_components, seed, threads):

    """Fit randomized PCA and return portable float32 arrays."""

    require(
        samples.ndim == 2
        and samples.dtype == np.float32,
        "PCA samples must be a float32 matrix",
    )

    require(
        0 < n_components <= min(samples.shape),
        "Invalid number of PCA components",
    )

    for start in range(0, len(samples), 4096):

        require(
            np.isfinite(samples[start:start + 4096]).all(),
            "Non-finite PCA fitting sample",
        )

    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=seed,
        whiten=False,
        iterated_power=POWER_ITERATIONS,
        n_oversamples=OVERSAMPLES,
        power_iteration_normalizer="QR",
        copy=True,
    )

    fit_started = time.perf_counter()

    with threadpool_limits(limits=threads):

        pca.fit(samples)

        fit_seconds = time.perf_counter() - fit_started

        arrays = {
            "mean": np.asarray(
                pca.mean_, dtype=np.float32
            ),
            "components": np.asarray(
                pca.components_, dtype=np.float32
            ),
            "explained_variance": np.asarray(
                pca.explained_variance_, dtype=np.float32
            ),
            "explained_variance_ratio": np.asarray(
                pca.explained_variance_ratio_,
                dtype=np.float32,
            ),
            "singular_values": np.asarray(
                pca.singular_values_, dtype=np.float32
            ),
        }

        orthogonality_error = validate_pca_arrays(
            **arrays
        )

        # Compare the portable matrix transformation with
        # scikit-learn's implementation.
        probe = samples[:min(64, len(samples))]

        expected = pca.transform(probe)

        actual = project_ipd(
            probe,
            arrays["mean"],
            arrays["components"],
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-4,
            atol=2e-5,
        )

        projection_error = float(
            np.abs(actual - expected).max()
        )

    validation = {
        "fit_seconds": fit_seconds,
        "max_orthogonality_error": orthogonality_error,
        "max_projection_absolute_difference": projection_error,
        "projection_equivalence_passed": True,
    }

    return arrays, validation


def verify_bundle(output):

    """Validate integrity and structure of a saved PCA bundle."""

    output = Path(output)

    report_path = output / "report.json"
    parameter_path = output / "pca_parameters.npz"
    manifest_path = output / "sampling_manifest.npz"

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    require(
        report["status"] == "PASS",
        "PCA report is not marked complete",
    )

    for path in (parameter_path, manifest_path):

        require(
            sha256_file(path)
            == report["artifact_sha256"][path.name],
            f"SHA256 mismatch: {path.name}",
        )

    with np.load(
        parameter_path,
        allow_pickle=False,
    ) as data:

        arrays = {
            key: data[key]
            for key in (
                "mean",
                "components",
                "explained_variance",
                "explained_variance_ratio",
                "singular_values",
            )
        }

    require(
        arrays["components"].shape
        == (OUTPUT_DIM, INPUT_DIM),
        "Saved PCA component shape mismatch",
    )

    validate_pca_arrays(**arrays)

    with np.load(
        manifest_path,
        allow_pickle=False,
    ) as data:

        meeting_ids = data["train_meetings"]
        meeting_indices = data["meeting_indices"]
        frame_indices = data["frame_indices"]
        quotas = data["sample_counts"]
        valid_counts = data["valid_counts"]

    require(
        meeting_ids.tolist() == report["train_meetings"]
        and len(meeting_ids) == 72
        and len(set(meeting_ids.tolist())) == 72,
        "Saved training meeting provenance mismatch",
    )

    require(
        meeting_indices.shape
        == frame_indices.shape
        == (SAMPLE_COUNT,),
        "Saved sampling manifest size mismatch",
    )

    require(
        quotas.shape == valid_counts.shape == (72,),
        "Saved meeting count shape mismatch",
    )

    require(
        int(valid_counts.sum()) == EXPECTED_TRAIN_VALID,
        "Saved training valid-frame count mismatch",
    )

    np.testing.assert_array_equal(
        quotas,
        allocate_samples(valid_counts, SAMPLE_COUNT),
    )

    require(
        np.all(meeting_indices >= 0)
        and np.all(meeting_indices < len(meeting_ids)),
        "Invalid saved meeting indices",
    )

    require(
        report["sample_count"] == SAMPLE_COUNT
        and report["development_frames_used"] == 0
        and report["test_frames_used"] == 0,
        "Invalid recorded fitting configuration",
    )

    require(
        len(report["meeting_provenance"]) == 72,
        "Missing meeting provenance",
    )

    for i, row in enumerate(report["meeting_provenance"]):

        selected = frame_indices[meeting_indices == i]

        require(
            row["meeting"] == meeting_ids[i]
            and row["split"] == "train"
            and row["valid_frames"] == valid_counts[i]
            and row["sampled_frames"] == quotas[i],
            "Saved meeting provenance inconsistency",
        )

        require(
            len(selected) == int(quotas[i])
            and len(selected) > 0
            and selected[0] >= 0
            and selected[-1] < row["frames"]
            and np.all(np.diff(selected) > 0),
            "Invalid saved frame selection",
        )

    cumulative = np.cumsum(
        arrays["explained_variance_ratio"],
        dtype=np.float64,
    )

    print("\nSAVED PCA MODEL VALIDATION")
    print("=" * 60)

    print("Mean shape:", arrays["mean"].shape)
    print("Components shape:", arrays["components"].shape)
    print("Component dtype:", arrays["components"].dtype)
    print("Training meetings:", len(meeting_ids))
    print("Sampled frames:", len(frame_indices))
    print("SHA256 integrity: PASS")
    print("Sampling manifest consistency: PASS")

    for dimension in VARIANCE_DIMENSIONS:

        saved = report["cumulative_explained_variance"][
            str(dimension)
        ]

        require(
            np.isclose(
                cumulative[dimension - 1],
                saved,
                rtol=0,
                atol=1e-9,
            ),
            "Saved variance report mismatch",
        )

        print(
            f"{dimension:3d} components: "
            f"{100 * cumulative[dimension - 1]:.4f}%"
        )

    print("PCA MODEL VALIDATION PASSED")


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--ipd-dir",
        type=Path,
        default=IPD_DIR,
    )

    parser.add_argument(
        "--label-dir",
        type=Path,
        default=LABELS,
    )

    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=AUDIT,
    )

    parser.add_argument(
        "--alignment-audit",
        type=Path,
        default=ALIGNMENT_AUDIT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            MODEL_DIR / "ipd_pca_512_seed42_n100000"
        ),
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--read-chunk-frames",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.cpu_threads < 1 or args.read_chunk_frames < 1:

        parser.error(
            "Thread count and chunk size must be positive"
        )

    output = args.output_dir.resolve()

    if args.verify_only:

        with threadpool_limits(limits=args.cpu_threads):
            verify_bundle(output)

        return

    if output.exists():
        raise FileExistsError(
            f"PCA output already exists: {output}"
        )

    run_started = time.perf_counter()
    started_at = utc_now()

    splits = read_official_splits(
        args.audit_dir
    )

    require(
        len(splits["train"]) == 72,
        "Expected 72 official training meetings",
    )

    training = read_training_audit(
        splits,
        args.alignment_audit,
    )

    split_hashes = {
        split: sha256_file(
            args.audit_dir / f"{split}_meetings.txt"
        )
        for split in splits
    }

    reserve_output(output)

    print("=" * 65, flush=True)
    print("TRAINING-ONLY IPD PCA FITTING", flush=True)
    print("=" * 65, flush=True)

    print("Training meetings:", len(training))
    print("Valid training frames:", f"{EXPECTED_TRAIN_VALID:,}")
    print("Sampled training frames:", f"{SAMPLE_COUNT:,}")
    print("Input dimensions:", INPUT_DIM)
    print("PCA dimensions:", OUTPUT_DIM)
    print("Seed:", SEED)
    print("Whitening: False")
    print("Output:", output, flush=True)

    sampling_started = time.perf_counter()

    (
        samples,
        sampled_meetings,
        sampled_frames,
        provenance,
    ) = collect_training_samples(
        training,
        args.ipd_dir,
        args.label_dir,
        SAMPLE_COUNT,
        SEED,
        args.read_chunk_frames,
    )

    sampling_seconds = (
        time.perf_counter() - sampling_started
    )

    print("\nSampling completed")
    print("Sample matrix:", samples.shape)
    print("Sample dtype:", samples.dtype)
    print(
        f"Sample RAM: {samples.nbytes / 1024**3:.3f} GiB"
    )
    print(
        f"Sampling duration: {sampling_seconds / 60:.2f} min"
    )

    meeting_ids = [
        row["meeting"]
        for row in training
    ]

    manifest_path = output / "sampling_manifest.npz"

    save_npz_atomic(
        manifest_path,
        train_meetings=np.asarray(meeting_ids),
        meeting_indices=sampled_meetings,
        frame_indices=sampled_frames,
        sample_counts=np.asarray(
            [row["sampled_frames"] for row in provenance],
            dtype=np.int64,
        ),
        valid_counts=np.asarray(
            [row["valid_frames"] for row in training],
            dtype=np.int64,
        ),
    )

    print("\nFitting randomized PCA...", flush=True)

    arrays, validation = fit_pca(
        samples,
        OUTPUT_DIM,
        SEED,
        args.cpu_threads,
    )

    del samples

    cumulative = np.cumsum(
        arrays["explained_variance_ratio"],
        dtype=np.float64,
    )

    variance_report = {
        str(dimension): float(cumulative[dimension - 1])
        for dimension in VARIANCE_DIMENSIONS
    }

    parameter_path = output / "pca_parameters.npz"

    save_npz_atomic(
        parameter_path,
        **arrays,
    )

    elapsed_seconds = time.perf_counter() - run_started

    report = {
        "status": "PASS",
        "started_at": started_at,
        "completed_at": utc_now(),
        "experiment": "all_pair_ipd_pca_512",
        "input_dimensions": INPUT_DIM,
        "output_dimensions": OUTPUT_DIM,
        "sample_count": SAMPLE_COUNT,
        "available_valid_training_frames":
            EXPECTED_TRAIN_VALID,
        "sampling_method": (
            "Proportional largest-remainder allocation; "
            "random valid frames without replacement; "
            "sorted frame indices per meeting"
        ),
        "seed": SEED,
        "train_meetings": meeting_ids,
        "development_frames_used": 0,
        "test_frames_used": 0,
        "pca_solver": "randomized",
        "whiten": False,
        "power_iterations": POWER_ITERATIONS,
        "oversamples": OVERSAMPLES,
        "power_iteration_normalizer": "QR",
        "dtype": "float32",
        "cpu_threads": args.cpu_threads,
        "read_chunk_frames": args.read_chunk_frames,
        "sampling_seconds": sampling_seconds,
        "fit_seconds": validation["fit_seconds"],
        "total_seconds": elapsed_seconds,
        "cumulative_explained_variance": variance_report,
        "unexplained_variance_fraction": (
            1.0 - variance_report["512"]
        ),
        "validation": validation,
        "input_ipd_directory": str(
            args.ipd_dir.resolve()
        ),
        "label_directory": str(
            args.label_dir.resolve()
        ),
        "alignment_audit_sha256": sha256_file(
            args.alignment_audit
        ),
        "split_file_sha256": split_hashes,
        "fitting_script_sha256": sha256_file(
            Path(__file__)
        ),
        "meeting_provenance": provenance,
        "artifact_sha256": {
            parameter_path.name:
                sha256_file(parameter_path),
            manifest_path.name:
                sha256_file(manifest_path),
        },
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
    }

    save_json_atomic(
        output / "report.json",
        report,
    )

    with threadpool_limits(limits=args.cpu_threads):
        verify_bundle(output)

    print("\n" + "=" * 65)
    print("IPD PCA FITTING COMPLETED")
    print("=" * 65)

    print(
        f"Sampling runtime: {sampling_seconds / 60:.2f} min"
    )

    print(
        f"PCA fitting runtime: "
        f"{validation['fit_seconds'] / 60:.2f} min"
    )

    print(
        f"Total runtime: {elapsed_seconds / 60:.2f} min"
    )

    print(
        f"Maximum orthogonality error: "
        f"{validation['max_orthogonality_error']:.3e}"
    )

    print(
        f"Maximum projection difference: "
        f"{validation['max_projection_absolute_difference']:.3e}"
    )

    print("Saved parameters:", parameter_path)
    print("Saved report:", output / "report.json")


if __name__ == "__main__":
    main()
