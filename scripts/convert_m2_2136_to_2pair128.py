"""Convert full M2 features into 2-pair, 128-bin IPD features."""

import argparse
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE = Path(r"D:\DeepLearning_AMI\m2_features")

DEST = (
    PROJECT_ROOT
    / "outputs"
    / "features"
    / "m2_2pairs_128bins"
)

PAIRS = [[1, 5], [2, 6]]
FULL_PAIRS = [[1, 5], [2, 6], [3, 7], [4, 8]]

BINS = np.linspace(0, 256, 128, dtype=np.int64)
SUFFIX = "_m2_2pair128"
CHUNK_FRAMES = 1024


def convert(meeting):
    src = SOURCE / f"{meeting}_m2_combined.npy"
    src_meta = SOURCE / f"{meeting}_m2_combined.json"

    dst = DEST / f"{meeting}{SUFFIX}.npy"
    dst_meta = DEST / f"{meeting}{SUFFIX}.json"
    partial = DEST / f"{meeting}{SUFFIX}.partial.npy"

    if dst.exists() and dst_meta.exists():
        meta = json.loads(dst_meta.read_text(encoding="utf-8"))
        existing = np.load(dst, mmap_mode="r", allow_pickle=False)

        valid = (
            existing.ndim == 2
            and existing.shape[1] == 592
            and existing.dtype == np.float32
            and meta.get("n_frames") == len(existing)
            and meta.get("microphone_pairs") == PAIRS
            and meta.get("ipd_selected_fft_bin_indices") == BINS.tolist()
            and meta.get("complete_meeting") is True
        )
        del existing

        if not valid:
            raise ValueError(f"{meeting}: existing output invalid")

        print(f"{meeting}: already completed", flush=True)
        return

    if dst.exists() or dst_meta.exists() or partial.exists():
        raise FileExistsError(f"{meeting}: incomplete existing output")

    meta = json.loads(src_meta.read_text(encoding="utf-8"))

    if meta.get("microphone_pairs") != FULL_PAIRS:
        raise ValueError(f"{meeting}: unexpected source microphone pairs")

    if meta.get("complete_meeting") is not True:
        raise ValueError(f"{meeting}: incomplete source recording")

    if not np.isclose(meta.get("mask_threshold_db"), -30.0):
        raise ValueError(f"{meeting}: unexpected IPD mask")

    x = np.load(src, mmap_mode="r", allow_pickle=False)

    if x.ndim != 2 or x.shape[1] != 2136:
        raise ValueError(f"{meeting}: unexpected source shape")

    if x.dtype != np.float32:
        raise ValueError(f"{meeting}: expected float32")

    n_frames = x.shape[0]

    if meta.get("n_frames") != n_frames:
        raise ValueError(f"{meeting}: frame count mismatch")

    y = np.lib.format.open_memmap(
        partial,
        mode="w+",
        dtype=np.float32,
        shape=(n_frames, 592),
    )

    for start in range(0, n_frames, CHUNK_FRAMES):
        end = min(start + CHUNK_FRAMES, n_frames)

        chunk = np.asarray(x[start:end])

        # Preserve microphone-01 log-Mel features.
        y[start:end, :80] = chunk[:, :80]

        # Original spatial shape: (frames, 4, 257, 2)
        ipd = chunk[:, 80:].reshape(-1, 4, 257, 2)

        # First two pairs, 128 selected FFT bins.
        selected = ipd[:, :2, BINS, :]

        # Flatten 2 * 128 * 2 = 512 IPD features.
        y[start:end, 80:] = selected.reshape(-1, 512)

        if not np.isfinite(y[start:end]).all():
            raise ValueError(f"{meeting}: non-finite output")

        # Exact numerical check of the selected features.
        np.testing.assert_array_equal(
            y[start:end, 80:],
            selected.reshape(-1, 512),
        )

    y.flush()
    del y, x

    partial.replace(dst)

    output_meta = {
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

    dst_meta.write_text(
        json.dumps(output_meta, indent=2),
        encoding="utf-8",
    )

    print(f"{meeting}: ({n_frames}, 592) PASS", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    assert len(BINS) == 128
    assert len(np.unique(BINS)) == 128
    assert BINS[0] == 0 and BINS[-1] == 256

    files = sorted(SOURCE.glob("*_m2_combined.npy"))

    if len(files) != 96:
        raise RuntimeError(f"Expected 96 source files, found {len(files)}")

    meetings = [
        file.name.removesuffix("_m2_combined.npy")
        for file in files
    ]

    if args.limit is not None:
        meetings = meetings[:args.limit]

    DEST.mkdir(parents=True, exist_ok=True)

    print("Microphone pairs:", PAIRS, flush=True)
    print("Selected bins:", BINS.tolist(), flush=True)
    print("Output features: 592", flush=True)

    for index, meeting in enumerate(meetings, 1):
        print(f"[{index}/{len(meetings)}] {meeting}", flush=True)
        convert(meeting)

    print("M2 2-PAIR 128-BIN CONVERSION COMPLETED", flush=True)


if __name__ == "__main__":
    main()
