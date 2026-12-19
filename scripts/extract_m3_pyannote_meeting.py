"""Extract frozen Pyannote intermediate features for one AMI meeting."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from pyannote.audio import Model
from pyannote.audio.core.task import (
    Specifications, Problem, Resolution
)

ROOT = Path(__file__).resolve().parents[1]
AMI = ROOT.parent / "amicorpus"
LABEL_DIR = ROOT / "outputs/labels"
OUT = ROOT / "outputs/features/m3_pyannote_128"

CHECKPOINT = Path(
    r"C:\Master 1st Sem\SPAI\Project"
    r"\models\pyannote-segmentation-3.0"
    r"\pytorch_model.bin"
)

SR = 16000
CHUNK_SECONDS = 10
HOP_SECONDS = 5
FEATURE_DIM = 128


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meeting", required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--ami-root", type=Path, default=AMI)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()

    meeting = args.meeting

    audio_path = (
        args.ami_root / meeting / "audio"
        / f"{meeting}.Array1-01.wav"
    )
    label_path = LABEL_DIR / f"{meeting}_frame_labels.npz"

    for path in (audio_path, label_path, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    destination = args.output_dir / f"{meeting}_m3_128.npy"
    metadata_path = args.output_dir / f"{meeting}_m3_128.json"

    if destination.exists() or metadata_path.exists():
        raise FileExistsError(
            "Output exists. Review it before overwriting."
        )

    torch.set_num_threads(args.cpu_threads)

    print("Loading audio...", flush=True)

    audio, sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=False,
    )

    if sample_rate != SR or audio.ndim != 1:
        raise ValueError("Expected mono 16 kHz audio")

    n_samples = len(audio)
    duration = n_samples / SR

    if duration < CHUNK_SECONDS:
        raise ValueError("Recording shorter than 10 seconds")

    with np.load(label_path, allow_pickle=False) as data:
        times = np.asarray(
            data["frame_times"], dtype=np.float64
        )
        labels = np.asarray(data["labels"])
        valid = np.asarray(data["valid_mask"])

    n_frames = len(times)

    if len(labels) != n_frames or len(valid) != n_frames:
        raise ValueError("Invalid AMI label lengths")

    expected = (
        np.arange(n_frames, dtype=np.float64) + 0.5
    ) * 0.01

    if not np.allclose(times, expected, atol=1e-9, rtol=0):
        raise ValueError("AMI frame timestamps do not match 10 ms")

    if times[-1] >= duration + 0.01:
        raise ValueError("Labels extend beyond audio")

    torch.serialization.add_safe_globals([
        torch.torch_version.TorchVersion,
        Specifications,
        Problem,
        Resolution,
    ])

    model = Model.from_pretrained(str(args.checkpoint))
    if model is None:
        raise RuntimeError("Could not load Pyannote model")

    model.eval()
    model.requires_grad_(False)

    geometry = model.receptive_field

    captured = []

    def hook_fn(module, inputs):
        captured.append(
            inputs[0].detach().cpu().numpy().copy()
        )

    handle = model.classifier.register_forward_pre_hook(hook_fn)

    chunk_size = CHUNK_SECONDS * SR
    hop_size = HOP_SECONDS * SR
    last_start = n_samples - chunk_size

    starts = list(range(0, last_start + 1, hop_size))

    if starts[-1] != last_start:
        starts.append(last_start)

    starts = sorted(set(starts))

    accumulated = np.zeros(
        (n_frames, FEATURE_DIM), dtype=np.float64
    )
    counts = np.zeros(n_frames, dtype=np.int32)

    print("Meeting:", meeting)
    print("Audio duration:", duration)
    print("AMI frames:", n_frames)
    print("Chunks:", len(starts))
    print("Pyannote feature step:", geometry.step)

    try:
        with torch.inference_mode():
            for number, start_sample in enumerate(starts, 1):
                segment = audio[
                    start_sample:start_sample + chunk_size
                ]

                waveform = torch.from_numpy(
                    np.ascontiguousarray(segment)
                ).reshape(1, 1, -1)

                captured.clear()
                output = model(waveform)

                if len(captured) != 1:
                    raise RuntimeError(
                        "Expected one feature capture per chunk"
                    )

                features = captured[0][0]

                if (
                    features.ndim != 2
                    or features.shape[1] != FEATURE_DIM
                    or features.shape[0] != output.shape[1]
                ):
                    raise ValueError("Unexpected Pyannote shape")

                if not np.isfinite(features).all():
                    raise ValueError("Non-finite native features")

                chunk_start = start_sample / SR
                chunk_end = (start_sample + chunk_size) / SR

                source_times = (
                    chunk_start
                    + geometry.start
                    + np.arange(len(features)) * geometry.step
                    + geometry.duration / 2
                )

                first = int(np.searchsorted(
                    times, chunk_start, side="left"
                ))
                last = int(np.searchsorted(
                    times, chunk_end, side="left"
                ))

                target = times[first:last]

                for dimension in range(FEATURE_DIM):
                    accumulated[first:last, dimension] += (
                        np.interp(
                            target,
                            source_times,
                            features[:, dimension],
                        )
                    )

                counts[first:last] += 1

                if number == 1 or number % 20 == 0:
                    print(
                        f"Chunk {number}/{len(starts)}",
                        flush=True,
                    )

    finally:
        handle.remove()

    if np.any(counts == 0):
        raise RuntimeError("Uncovered AMI frames")

    aligned = (
        accumulated / counts[:, None]
    ).astype(np.float32)

    if aligned.shape != (n_frames, FEATURE_DIM):
        raise ValueError("Incorrect aligned shape")

    if not np.isfinite(aligned).all():
        raise ValueError("Non-finite aligned features")

    # Write features only after validation.
    np.save(destination, aligned)

    metadata = {
        "meeting": meeting,
        "model": "pyannote/segmentation-3.0",
        "model_layer": "classifier_input",
        "n_frames": n_frames,
        "feature_dim": FEATURE_DIM,
        "sample_rate": SR,
        "audio_duration_seconds": duration,
        "native_frame_step": geometry.step,
        "native_receptive_field_duration": geometry.duration,
        "chunk_seconds": CHUNK_SECONDS,
        "hop_seconds": HOP_SECONDS,
        "chunks_processed": len(starts),
        "alignment": "linear_interpolation_mean_overlap",
        "min_chunk_contributions": int(counts.min()),
        "max_chunk_contributions": int(counts.max()),
        "valid_ami_frames": int(valid.sum()),
        "features_complete": True,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nFULL MEETING VALIDATION")
    print("=" * 50)
    print("Meeting:", meeting)
    print("Feature shape:", aligned.shape)
    print("Feature mean:", float(aligned.mean()))
    print("Feature std:", float(aligned.std()))
    print("Chunk contributions:", counts.min(), counts.max())
    print("Saved:", destination)
    print("\nM3 FULL MEETING EXTRACTION PASS")


if __name__ == "__main__":
    main()
