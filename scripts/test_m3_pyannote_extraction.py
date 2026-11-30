"""Test frozen Pyannote feature extraction on 30 seconds of AMI audio."""

from pathlib import Path
import json

import numpy as np
import soundfile as sf
import torch

from pyannote.audio import Model
from pyannote.audio.core.task import (
    Specifications,
    Problem,
    Resolution,
)

ROOT = Path(__file__).resolve().parents[1]

AUDIO = (
    ROOT.parent
    / "amicorpus"
    / "ES2003a"
    / "audio"
    / "ES2003a.Array1-01.wav"
)

LABELS = ROOT / "outputs/labels/ES2003a_frame_labels.npz"

MODEL = Path(
    r"C:\Master 1st Sem\SPAI\Project"
    r"\models\pyannote-segmentation-3.0"
    r"\pytorch_model.bin"
)

OUT = ROOT / "outputs/features/m3_pyannote_128/test"

SR = 16000
CHUNK_SECONDS = 10
HOP_SECONDS = 5
TEST_SECONDS = 30
FRAME_STEP = 0.01


def main():
    for path in (AUDIO, LABELS, MODEL):
        if not path.is_file():
            raise FileNotFoundError(path)

    torch.set_num_threads(4)

    # Load first 30 seconds only.
    with sf.SoundFile(str(AUDIO)) as file:
        if file.samplerate != SR or file.channels != 1:
            raise ValueError("Expected mono 16 kHz WAV")

        audio = file.read(
            frames=TEST_SECONDS * SR,
            dtype="float32",
            always_2d=False,
        )

    if len(audio) != TEST_SECONDS * SR:
        raise ValueError("Audio is shorter than 30 seconds")

    print("Audio:", AUDIO)
    print("Audio samples:", len(audio))
    print("Audio duration:", len(audio) / SR)

    # Load existing AMI reference timing.
    with np.load(LABELS, allow_pickle=False) as data:
        reference_times = np.asarray(
            data["frame_times"][:3000],
            dtype=np.float64,
        )
        reference_labels = np.asarray(data["labels"][:3000])
        valid_mask = np.asarray(data["valid_mask"][:3000])

    target_times = (
        np.arange(3000, dtype=np.float64) + 0.5
    ) * FRAME_STEP

    if not np.allclose(
        reference_times,
        target_times,
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("AMI frame timestamp mismatch")

    print("Reference frames:", len(reference_times))
    print("Valid frames:", int(valid_mask.sum()))

    # Load the trusted local EAR-1 checkpoint.
    torch.serialization.add_safe_globals([
        torch.torch_version.TorchVersion,
        Specifications,
        Problem,
        Resolution,
    ])

    model = Model.from_pretrained(str(MODEL))
    if model is None:
        raise RuntimeError("Checkpoint loading failed")

    model.eval()
    model.requires_grad_(False)

    frame_geometry = model.receptive_field

    print("Pyannote feature step:", frame_geometry.step)
    print("Receptive-field duration:", frame_geometry.duration)

    captured = []

    def capture(module, inputs):
        if len(inputs) != 1:
            raise RuntimeError("Unexpected classifier input")

        captured.append(
            inputs[0].detach().cpu().numpy().copy()
        )

    hook = model.classifier.register_forward_pre_hook(capture)

    combined = np.zeros((3000, 128), dtype=np.float64)
    counts = np.zeros(3000, dtype=np.int32)

    chunk_samples = CHUNK_SECONDS * SR

    try:
        with torch.inference_mode():
            for start_seconds in range(
                0,
                TEST_SECONDS - CHUNK_SECONDS + 1,
                HOP_SECONDS,
            ):
                start_sample = start_seconds * SR

                segment = audio[
                    start_sample:start_sample + chunk_samples
                ]

                waveform = torch.from_numpy(
                    np.ascontiguousarray(segment)
                ).reshape(1, 1, -1)

                captured.clear()

                prediction = model(waveform)

                if len(captured) != 1:
                    raise RuntimeError(
                        "Expected exactly one feature capture"
                    )

                features = captured[0]

                if features.ndim != 3 or features.shape[0] != 1:
                    raise ValueError("Unexpected feature shape")

                features = features[0]

                if features.shape[1] != 128:
                    raise ValueError("Expected 128 features")

                if features.shape[0] != prediction.shape[1]:
                    raise ValueError("Feature/output mismatch")

                # True frame centers of this audio chunk.
                source_times = (
                    start_seconds
                    + frame_geometry.start
                    + (
                        np.arange(len(features), dtype=np.float64)
                        * frame_geometry.step
                    )
                    + frame_geometry.duration / 2
                )

                # Target frames covered by this 10-second chunk.
                selected = (
                    (target_times >= start_seconds)
                    & (target_times < start_seconds + CHUNK_SECONDS)
                )

                indices = np.flatnonzero(selected)
                t = target_times[indices]

                # Interpolate each feature dimension.
                aligned = np.empty(
                    (len(indices), 128),
                    dtype=np.float64,
                )

                for dim in range(128):
                    aligned[:, dim] = np.interp(
                        t,
                        source_times,
                        features[:, dim],
                    )

                combined[indices] += aligned
                counts[indices] += 1

                print(
                    f"Chunk {start_seconds:02d}-"
                    f"{start_seconds + CHUNK_SECONDS:02d}s "
                    f"| Native: {features.shape} "
                    f"| Target frames: {len(indices)}",
                    flush=True,
                )

    finally:
        hook.remove()

    if np.any(counts == 0):
        raise RuntimeError("Some AMI frames received no features")

    aligned_features = (
        combined / counts[:, None]
    ).astype(np.float32)

    if aligned_features.shape != (3000, 128):
        raise ValueError("Unexpected final shape")

    if not np.isfinite(aligned_features).all():
        raise ValueError("NaN or Inf detected")

    OUT.mkdir(parents=True, exist_ok=True)

    np.save(
        OUT / "ES2003a_first30s_m3.npy",
        aligned_features,
    )

    np.savez_compressed(
        OUT / "ES2003a_first30s_alignment.npz",
        frame_times=target_times,
        labels=reference_labels,
        valid_mask=valid_mask,
        contributing_chunks=counts,
    )

    metadata = {
        "meeting": "ES2003a",
        "test_seconds": TEST_SECONDS,
        "feature_dimension": 128,
        "frames": 3000,
        "chunk_seconds": CHUNK_SECONDS,
        "chunk_hop_seconds": HOP_SECONDS,
        "native_frame_step_seconds": frame_geometry.step,
        "native_frame_duration_seconds": frame_geometry.duration,
        "model": "pyannote/segmentation-3.0",
        "layer": "classifier_input",
        "alignment": "linear_interpolation_mean_overlap",
    }

    (
        OUT / "ES2003a_first30s_metadata.json"
    ).write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL VALIDATION")
    print("=" * 50)
    print("Features:", aligned_features.shape)
    print("Mean:", float(aligned_features.mean()))
    print("Std:", float(aligned_features.std()))
    print("Minimum chunk contributions:", int(counts.min()))
    print("Maximum chunk contributions:", int(counts.max()))
    print("Output:", OUT)
    print("\nM3 PYANNOTE EXTRACTION TEST PASS")


if __name__ == "__main__":
    main()
