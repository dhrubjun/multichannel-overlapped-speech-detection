"""Convert 2136-feature M2 recordings to 592 features, without audio extraction."""

import argparse
import json
from pathlib import Path

import numpy as np


SOURCE = Path(r"D:\DeepLearning_AMI\m2_features")
DEST = Path(r"D:\DeepLearning_AMI\m2_compact_592")

PROJECT = Path(__file__).resolve().parents[1]
COMPACT_336 = PROJECT / "outputs" / "features" / "m2_compact_336"

BINS = np.linspace(0, 256, 64, dtype=np.int64)
PAIRS = [[1, 5], [2, 6], [3, 7], [4, 8]]

EXPECTED_BINS = [
    0, 4, 8, 12, 16, 20, 24, 28,
    32, 36, 40, 44, 48, 52, 56, 60,
    65, 69, 73, 77, 81, 85, 89, 93,
    97, 101, 105, 109, 113, 117, 121, 125,
    130, 134, 138, 142, 146, 150, 154, 158,
    162, 166, 170, 174, 178, 182, 186, 190,
    195, 199, 203, 207, 211, 215, 219, 223,
    227, 231, 235, 239, 243, 247, 251, 256,
]


def convert(meeting, chunk_frames=1024):
    src = SOURCE / f"{meeting}_m2_combined.npy"
    src_meta = SOURCE / f"{meeting}_m2_combined.json"

    dst = DEST / f"{meeting}_m2_592.npy"
    dst_meta = DEST / f"{meeting}_m2_592.json"
    partial = DEST / f"{meeting}_m2_592.partial.npy"

    if dst.exists() and dst_meta.exists():
        x_existing = np.load(dst, mmap_mode="r", allow_pickle=False)
        metadata = json.loads(dst_meta.read_text(encoding="utf-8"))
        valid = (
            x_existing.ndim == 2
            and x_existing.shape[1] == 592
            and x_existing.dtype == np.float32
            and metadata.get("n_frames") == len(x_existing)
            and metadata.get("ipd_selected_fft_bin_indices") == BINS.tolist()
            and metadata.get("microphone_pairs") == PAIRS
        )
        del x_existing

        if not valid:
            raise ValueError(f"{meeting}: existing output failed validation")

        print(f"{meeting}: already completed", flush=True)
        return

    if dst.exists() or dst_meta.exists() or partial.exists():
        raise FileExistsError(f"{meeting}: incomplete existing output")

    if not src.is_file() or not src_meta.is_file():
        raise FileNotFoundError(f"{meeting}: missing source file or metadata")

    source_metadata = json.loads(src_meta.read_text(encoding="utf-8"))

    if source_metadata.get("microphone_pairs") != PAIRS:
        raise ValueError(f"{meeting}: unexpected microphone pair order")

    if source_metadata.get("complete_meeting") is not True:
        raise ValueError(f"{meeting}: source meeting is not complete")

    if not np.isclose(source_metadata.get("mask_threshold_db"), -30.0):
        raise ValueError(f"{meeting}: unexpected IPD masking threshold")

    x = np.load(src, mmap_mode="r", allow_pickle=False)

    if x.ndim != 2 or x.shape[1] != 2136 or x.dtype != np.float32:
        raise ValueError(f"{meeting}: invalid source dimensions or dtype")

    n_frames = len(x)

    if source_metadata.get("n_frames") != n_frames:
        raise ValueError(f"{meeting}: source metadata frame mismatch")

    y = np.lib.format.open_memmap(
        partial,
        mode="w+",
        dtype=np.float32,
        shape=(n_frames, 592),
    )

    for start in range(0, n_frames, chunk_frames):
        end = min(start + chunk_frames, n_frames)

        chunk = np.asarray(x[start:end])

        # Preserve 80 original log-Mel features.
        y[start:end, :80] = chunk[:, :80]

        # Full IPD dimensions:
        # 4 microphone pairs x 257 FFT bins x (cos, sin).
        ipd = chunk[:, 80:].reshape(-1, 4, 257, 2)

        # Select the exact 64 FFT bins from M2-336.
        selected = ipd[:, :, BINS, :]

        # 4 x 64 x 2 = 512 spatial features.
        y[start:end, 80:] = selected.reshape(-1, 512)

        if not np.isfinite(y[start:end]).all():
            raise ValueError(f"{meeting}: non-finite features")

    y.flush()
    del y, x

    # Preserve source data if comparison fails.
    old_path = COMPACT_336 / f"{meeting}_m2_336.npy"
    if old_path.exists():
        old = np.load(old_path, mmap_mode="r", allow_pickle=False)
        new = np.load(partial, mmap_mode="r", allow_pickle=False)

        if old.shape != (n_frames, 336):
            raise ValueError(f"{meeting}: unexpected old compact shape")

        # Compare beginning, middle and end without loading entire files.
        positions = [
            0,
            max(0, n_frames // 2 - 512),
            max(0, n_frames - 1024),
        ]

        for pos in positions:
            stop = min(pos + 1024, n_frames)
            np.testing.assert_allclose(
                new[pos:stop, :336],
                old[pos:stop],
                rtol=1e-6,
                atol=1e-6,
                err_msg=f"{meeting}: M2-336 compatibility mismatch",
            )

        del old, new
        print(f"{meeting}: M2-336 compatibility PASS", flush=True)

    partial.replace(dst)

    metadata = {
        "meeting": meeting,
        "n_frames": n_frames,
        "n_features": 592,
        "sample_rate": 16000,
        "hop_samples": 160,
        "logmel_channels": [1],
        "microphone_pairs": PAIRS,
        "ipd_components": ["cos", "sin"],
        "ipd_selected_fft_bin_indices": BINS.tolist(),
        "ipd_bin_frequencies_hz": (
            BINS.astype(float) * 16000 / 512
        ).tolist(),
        "ipd_mask_threshold_db": -30.0,
        "feature_order": [
            "logmel_mic01_80",
            "flattened_ipd_512",
        ],
        "source_features": str(src),
        "complete_meeting": True,
    }

    dst_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"{meeting}: ({n_frames}, 592) PASS", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    np.testing.assert_array_equal(BINS, EXPECTED_BINS)

    files = sorted(SOURCE.glob("*_m2_combined.npy"))

    if len(files) != 96:
        raise RuntimeError(f"Expected 96 source files, found {len(files)}")

    meetings = [p.name.replace("_m2_combined.npy", "") for p in files]

    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        meetings = meetings[:args.limit]

    DEST.mkdir(parents=True, exist_ok=True)

    print(f"Converting {len(meetings)} meetings", flush=True)
    print(f"Source: {SOURCE}", flush=True)
    print(f"Output: {DEST}", flush=True)

    for index, meeting in enumerate(meetings, 1):
        print(f"[{index}/{len(meetings)}] {meeting}", flush=True)
        convert(meeting)

    print("M2-592 CONVERSION COMPLETED", flush=True)


if __name__ == "__main__":
    main()
