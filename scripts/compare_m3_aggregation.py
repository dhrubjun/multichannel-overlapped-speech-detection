"""Compare three Pyannote chunk aggregation methods on ES2003a."""

from pathlib import Path
import json

import numpy as np
import soundfile as sf
import torch

from pyannote.audio import Model
from pyannote.audio.core.task import (
    Specifications, Problem, Resolution
)

ROOT = Path(__file__).resolve().parents[1]

AUDIO = (
    ROOT.parent / "amicorpus" / "ES2003a" / "audio"
    / "ES2003a.Array1-01.wav"
)

CHECKPOINT = Path(
    r"C:\Master 1st Sem\SPAI\Project"
    r"\models\pyannote-segmentation-3.0"
    r"\pytorch_model.bin"
)

REFERENCE = (
    ROOT / "outputs/features/m3_pyannote_128/test"
    / "ES2003a_first30s_m3.npy"
)

OUT = (
    ROOT / "outputs/features/m3_pyannote_128"
    / "aggregation_audit"
)

SR = 16000
DURATION = 30
CHUNK = 10
HOP = 5
DIM = 128
EDGE_WEIGHT = 0.05

STARTS = tuple(range(0, DURATION - CHUNK + 1, HOP))
TARGET_TIMES = (np.arange(DURATION * 100) + 0.5) * 0.01


def extract_chunks():
    """Extract each chunk once, then reuse for all methods."""

    torch.set_num_threads(4)

    with sf.SoundFile(str(AUDIO)) as file:
        if file.samplerate != SR or file.channels != 1:
            raise ValueError("Expected 16 kHz mono WAV")

        audio = file.read(
            frames=DURATION * SR,
            dtype="float32",
            always_2d=False,
        )

    if len(audio) != DURATION * SR:
        raise ValueError("Recording too short")

    torch.serialization.add_safe_globals([
        torch.torch_version.TorchVersion,
        Specifications,
        Problem,
        Resolution,
    ])

    model = Model.from_pretrained(str(CHECKPOINT))

    if model is None:
        raise RuntimeError("Unable to load checkpoint")

    model.eval()
    model.requires_grad_(False)

    geometry = model.receptive_field
    captured = []

    def hook_fn(module, inputs):
        if len(inputs) != 1:
            raise RuntimeError("Unexpected classifier inputs")

        captured.append(
            inputs[0].detach().cpu().numpy().copy()
        )

    hook = model.classifier.register_forward_pre_hook(hook_fn)

    chunks = []

    try:
        with torch.inference_mode():
            for start in STARTS:
                segment = audio[
                    start * SR:(start + CHUNK) * SR
                ]

                waveform = torch.from_numpy(
                    np.ascontiguousarray(segment)
                ).reshape(1, 1, -1)

                captured.clear()
                output = model(waveform)

                if len(captured) != 1:
                    raise RuntimeError(
                        "Expected exactly one feature capture"
                    )

                features = captured[0][0]

                if (
                    features.ndim != 2
                    or features.shape[1] != DIM
                    or features.shape[0] != output.shape[1]
                ):
                    raise ValueError("Unexpected feature shape")

                native_times = (
                    start
                    + geometry.start
                    + np.arange(len(features)) * geometry.step
                    + geometry.duration / 2
                )

                # Only include frames within this audio chunk.
                mask = (
                    (TARGET_TIMES >= start)
                    & (TARGET_TIMES < start + CHUNK)
                )

                indices = np.flatnonzero(mask)
                target = TARGET_TIMES[indices]

                # Same interpolation as our earlier M3 test.
                interpolated = np.column_stack([
                    np.interp(
                        target,
                        native_times,
                        features[:, d],
                    )
                    for d in range(DIM)
                ])

                if not np.isfinite(interpolated).all():
                    raise ValueError("Non-finite features")

                # Position relative to the chunk center.
                distance = np.abs(
                    target - (start + CHUNK / 2)
                )

                # Triangular weights with a 0.05 edge floor.
                weights = EDGE_WEIGHT + (
                    1 - EDGE_WEIGHT
                ) * np.maximum(
                    0.0,
                    1.0 - distance / (CHUNK / 2),
                )

                chunks.append({
                    "start": start,
                    "indices": indices,
                    "features": interpolated,
                    "distance": distance,
                    "weights": weights,
                })

                print(
                    f"Extracted {start:02d}-"
                    f"{start + CHUNK:02d}s: "
                    f"{features.shape}",
                    flush=True,
                )

    finally:
        hook.remove()

    return chunks


def aggregate(chunks):
    n = len(TARGET_TIMES)

    equal_sum = np.zeros((n, DIM), dtype=np.float64)
    equal_count = np.zeros(n, dtype=np.int32)

    weighted_sum = np.zeros((n, DIM), dtype=np.float64)
    weight_total = np.zeros(n, dtype=np.float64)

    selected = np.zeros((n, DIM), dtype=np.float64)
    best_distance = np.full(n, np.inf)
    selected_chunk = np.full(n, -1, dtype=np.int32)

    for chunk_number, chunk in enumerate(chunks):
        idx = chunk["indices"]
        x = chunk["features"]
        w = chunk["weights"]
        dist = chunk["distance"]

        # A: Equal averaging.
        equal_sum[idx] += x
        equal_count[idx] += 1

        # B: Center-weighted averaging.
        weighted_sum[idx] += w[:, None] * x
        weight_total[idx] += w

        # C: Keep the most-central chunk representation.
        better = dist < best_distance[idx]
        chosen_idx = idx[better]

        selected[chosen_idx] = x[better]
        best_distance[chosen_idx] = dist[better]
        selected_chunk[chosen_idx] = chunk_number

    if np.any(equal_count == 0):
        raise RuntimeError("Uncovered frames")

    if np.any(weight_total <= 0):
        raise RuntimeError("Invalid weight total")

    if np.any(selected_chunk < 0):
        raise RuntimeError("Missing center selections")

    results = {
        "equal": (equal_sum / equal_count[:, None]).astype(
            np.float32
        ),
        "weighted": (
            weighted_sum / weight_total[:, None]
        ).astype(np.float32),
        "center": selected.astype(np.float32),
    }

    return results, equal_count, selected_chunk


def frame_jumps(x):
    """Euclidean feature change between adjacent 10 ms frames."""
    return np.linalg.norm(
        np.diff(x.astype(np.float64), axis=0),
        axis=1,
    )


def main():
    for path in (AUDIO, CHECKPOINT, REFERENCE):
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(
            "Audit directory is not empty. Review existing outputs."
        )

    print("M3 AGGREGATION COMPARISON")
    print("=" * 60)

    chunks = extract_chunks()
    results, counts, selected_chunk = aggregate(chunks)

    # Verify method A exactly reproduces the original test.
    reference = np.load(REFERENCE, allow_pickle=False)

    if reference.shape != (3000, 128):
        raise ValueError("Unexpected reference array shape")

    equal_error = np.abs(results["equal"] - reference)

    print("\nREFERENCE REPRODUCTION")
    print("=" * 60)
    print("Mean absolute error:", equal_error.mean())
    print("Maximum absolute error:", equal_error.max())

    if equal_error.max() > 1e-5:
        raise RuntimeError(
            "Equal averaging does not reproduce the original test"
        )

    changes = np.flatnonzero(
        selected_chunk[1:] != selected_chunk[:-1]
    )

    print("\nCENTER-SELECTION TRANSITIONS")
    print("=" * 60)

    for index in changes:
        print(
            f"Transition at approximately "
            f"{TARGET_TIMES[index + 1]:.3f}s: "
            f"chunk {selected_chunk[index]} to "
            f"{selected_chunk[index + 1]}"
        )

    summary = {}

    print("\nTEMPORAL CONTINUITY")
    print("=" * 60)

    for name, x in results.items():
        if x.shape != (3000, DIM):
            raise ValueError(f"Incorrect shape: {name}")

        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite values: {name}")

        jumps = frame_jumps(x)

        # Changes exactly at center-selection switch points.
        seam_jumps = jumps[changes]

        # Reference distribution away from all switch points.
        background = np.ones(len(jumps), dtype=bool)

        for index in changes:
            lo = max(0, index - 10)
            hi = min(len(jumps), index + 11)
            background[lo:hi] = False

        typical = jumps[background]

        if len(typical) == 0:
            raise RuntimeError("No background frames")

        median_typical = float(np.median(typical))
        mean_seam = float(np.mean(seam_jumps))

        ratio = mean_seam / max(median_typical, 1e-12)

        summary[name] = {
            "shape": list(x.shape),
            "mean": float(x.mean()),
            "std": float(x.std()),
            "median_frame_jump": float(np.median(jumps)),
            "p95_frame_jump": float(np.percentile(jumps, 95)),
            "background_median_jump": median_typical,
            "mean_seam_jump": mean_seam,
            "seam_to_background_ratio": ratio,
        }

        print(f"\n{name.upper()}")
        print("Median frame jump:", f"{np.median(jumps):.5f}")
        print("95th percentile jump:", f"{np.percentile(jumps, 95):.5f}")
        print("Mean seam jump:", f"{mean_seam:.5f}")
        print("Seam/background ratio:", f"{ratio:.3f}")

    print("\nBETWEEN-METHOD DIFFERENCES")
    print("=" * 60)

    pairs = (
        ("equal", "weighted"),
        ("equal", "center"),
        ("weighted", "center"),
    )

    for left, right in pairs:
        diff = results[left] - results[right]
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff.astype(np.float64) ** 2)))

        print(
            f"{left} vs {right}: "
            f"MAE={mae:.5f}, RMSE={rmse:.5f}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    for name, x in results.items():
        np.save(
            OUT / f"ES2003a_first30s_{name}.npy",
            x,
        )

    metadata = {
        "meeting": "ES2003a",
        "duration_seconds": DURATION,
        "chunk_seconds": CHUNK,
        "hop_seconds": HOP,
        "feature_dim": DIM,
        "center_weight_edge_floor": EDGE_WEIGHT,
        "frame_contributions_min": int(counts.min()),
        "frame_contributions_max": int(counts.max()),
        "center_selection_transition_times": [
            float(TARGET_TIMES[i + 1]) for i in changes
        ],
        "metrics": summary,
    }

    (OUT / "comparison.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nOUTPUT:", OUT)
    print("\nM3 AGGREGATION COMPARISON PASS")


if __name__ == "__main__":
    main()
