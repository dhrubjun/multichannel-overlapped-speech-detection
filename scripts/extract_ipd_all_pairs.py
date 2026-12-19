"""Extract compact IPD features for all 28 AMI microphone pairs."""

import argparse
import json
import shutil
import wave
from itertools import combinations
from pathlib import Path

import numpy as np

from src.features.ipd import extract_ipd


ROOT = Path(__file__).resolve().parents[1]
AMI_ROOT = ROOT.parent / "amicorpus"
OUTPUT_DIR = Path(r"D:\DeepLearning_AMI\ipd_all_pairs_3584")
LEGACY_DIR = Path(r"D:\DeepLearning_AMI\m2_compact_592")

FS = 16000
HOP = 160
RIGHT_CONTEXT = 280

PAIRS = list(combinations(range(8), 2))
ORIGINAL_PAIRS = [(0, 4), (1, 5), (2, 6), (3, 7)]

BINS = np.linspace(0, 256, 64, dtype=np.int64)
N_FEATURES = len(PAIRS) * len(BINS) * 2


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--meeting", required=True)
    parser.add_argument("--ami-root", type=Path, default=AMI_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--chunk-frames", type=int, default=1000)
    parser.add_argument("--max-frames", type=int, default=None)

    args = parser.parse_args()

    if args.chunk_frames < 1:
        parser.error("--chunk-frames must be positive")

    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")

    meeting = args.meeting

    label_path = (
        ROOT / "outputs" / "labels"
        / f"{meeting}_frame_labels.npz"
    )

    with np.load(label_path, allow_pickle=False) as data:
        total_frames = len(data["labels"])
        label_times = data["frame_times"]
        valid_mask = data["valid_mask"]

    if len(label_times) != total_frames or len(valid_mask) != total_frames:
        raise ValueError("Invalid label arrays")

    n_frames = total_frames

    if args.max_frames is not None:
        n_frames = min(total_frames, args.max_frames)

    smoke = n_frames < total_frames
    suffix = "_smoke" if smoke else ""

    if not args.output_dir.is_dir():
        raise FileNotFoundError(args.output_dir)

    output_path = (
        args.output_dir
        / f"{meeting}_ipd_3584{suffix}.npy"
    )

    metadata_path = output_path.with_suffix(".json")
    partial = output_path.with_suffix(".partial.npy")

    if any(p.exists() for p in (output_path, metadata_path, partial)):
        raise FileExistsError("Output or partial file already exists")

    required_bytes = n_frames * N_FEATURES * 4

    if shutil.disk_usage(args.output_dir).free < required_bytes + 1024**3:
        raise OSError("Insufficient free disk space")

    audio_dir = args.ami_root / meeting / "audio"

    wav_files = []

    try:
        for mic in range(1, 9):
            path = audio_dir / f"{meeting}.Array1-{mic:02d}.wav"
            wav = wave.open(str(path), "rb")
            wav_files.append(wav)

            if (
                wav.getframerate() != FS
                or wav.getnchannels() != 1
                or wav.getsampwidth() != 2
                or wav.getcomptype() != "NONE"
            ):
                raise ValueError(f"Invalid WAV format: {path}")

        lengths = [wav.getnframes() for wav in wav_files]

        if len(set(lengths)) != 1:
            raise ValueError("Microphone lengths differ")

        total_samples = lengths[0]

        if round(total_samples / HOP) != total_frames:
            raise ValueError("Audio and label frame counts differ")

        output = np.lib.format.open_memmap(
            partial,
            mode="w+",
            dtype=np.float32,
            shape=(n_frames, N_FEATURES),
        )

        legacy_path = LEGACY_DIR / f"{meeting}_m2_592.npy"

        legacy = (
            np.load(legacy_path, mmap_mode="r")
            if legacy_path.exists() else None
        )

        if legacy is not None and legacy.shape != (total_frames, 592):
            raise ValueError("Unexpected legacy feature shape")

        original_indices = [
            PAIRS.index(pair) for pair in ORIGINAL_PAIRS
        ]

        print("Meeting:", meeting)
        print("Microphone pairs:", len(PAIRS))
        print("Selected FFT bins:", len(BINS))
        print("Output shape:", output.shape)
        print("Smoke test:", smoke)

        for start in range(0, n_frames, args.chunk_frames):

            count = min(args.chunk_frames, n_frames - start)
            context = 1 if start > 0 else 0

            read_start = (start - context) * HOP
            last_frame = start + count - 1

            read_end = min(
                total_samples,
                last_frame * HOP + RIGHT_CONTEXT,
            )

            read_count = read_end - read_start
            channels = []

            for wav in wav_files:
                wav.setpos(read_start)
                raw = wav.readframes(read_count)

                signal = (
                    np.frombuffer(raw, dtype="<i2")
                    .astype(np.float32) / 32768.0
                )

                if len(signal) != read_count:
                    raise ValueError("Incomplete audio read")

                channels.append(signal)

            audio = np.stack(channels)

            ipd, times = extract_ipd(
                audio,
                n_frames=count + context,
                mic_pairs=PAIRS,
                mask_threshold_db=-30.0,
            )

            ipd = ipd[context:]
            times = times[context:] + read_start / FS

            np.testing.assert_allclose(
                times,
                label_times[start:start + count],
                rtol=0,
                atol=1e-9,
            )

            # Select bins only after the original energy masking.
            selected = np.take(ipd, BINS, axis=2)

            if selected.shape != (count, 28, 64, 2):
                raise ValueError("Unexpected IPD shape")

            flat = selected.reshape(count, N_FEATURES)

            if not np.isfinite(flat).all():
                raise ValueError("Non-finite IPD features")

            if np.abs(flat).max() > 1.00001:
                raise ValueError("IPD values outside expected range")

            # Verify compatibility with the original four pairs.
            if legacy is not None:
                old = legacy[start:start + count, 80:592]

                new = selected[:, original_indices, :, :]
                new = new.reshape(count, 512)

                np.testing.assert_allclose(
                    new,
                    old,
                    rtol=1e-6,
                    atol=1e-6,
                )

            output[start:start + count] = flat

            print(
                f"Frames {start:,} to "
                f"{start + count - 1:,}: PASS",
                flush=True,
            )

        output.flush()
        del output

        partial.replace(output_path)

        metadata = {
            "meeting": meeting,
            "n_frames": n_frames,
            "n_features": N_FEATURES,
            "dtype": "float32",
            "sample_rate": FS,
            "window_samples": 400,
            "hop_samples": HOP,
            "n_fft": 512,
            "microphone_pairs": [
                [i + 1, j + 1] for i, j in PAIRS
            ],
            "fft_bin_indices": BINS.tolist(),
            "ipd_components": ["cos", "sin"],
            "mask_threshold_db": -30.0,
            "feature_order": "pair, frequency_bin, component",
            "legacy_comparison_passed": legacy is not None,
            "smoke_test": smoke,
            "complete_meeting": not smoke,
        }

        metadata_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        print("\nALL-PAIR IPD EXTRACTION COMPLETED")
        print("Output:", output_path)
        print("Metadata:", metadata_path)
        print(
            "Legacy four-pair comparison:",
            "PASS" if legacy is not None else "NOT AVAILABLE"
        )

    finally:
        for wav in wav_files:
            wav.close()


if __name__ == "__main__":
    main()
