"""Check Pyannote feature consistency across overlapping audio chunks."""

from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from pyannote.audio import Model
from pyannote.audio.core.task import (
    Specifications, Problem, Resolution
)

ROOT = Path.cwd()

audio_path = (
    ROOT.parent / "amicorpus" / "ES2003a"
    / "audio" / "ES2003a.Array1-01.wav"
)

checkpoint = Path(
    r"C:\Master 1st Sem\SPAI\Project"
    r"\models\pyannote-segmentation-3.0"
    r"\pytorch_model.bin"
)

test_path = (
    ROOT / "outputs/features/m3_pyannote_128/test"
    / "ES2003a_first30s_m3.npy"
)

full_path = (
    ROOT / "outputs/features/m3_pyannote_128"
    / "ES2003a_m3_128.npy"
)

# First check that our two saved extraction methods agree.
test = np.load(test_path)
full = np.load(full_path, mmap_mode="r")

assert test.shape == (3000, 128)
assert full.shape[1] == 128

difference = np.abs(
    test.astype(np.float64)
    - np.asarray(full[:3000], dtype=np.float64)
)

print("SAVED FEATURE CONSISTENCY")
print("=" * 55)
print("Max absolute difference:", difference.max())
print("Mean absolute difference:", difference.mean())

# Now compare features for the same audio frames when
# those frames appear in different 10-second chunks.
torch.set_num_threads(4)

torch.serialization.add_safe_globals([
    torch.torch_version.TorchVersion,
    Specifications,
    Problem,
    Resolution,
])

model = Model.from_pretrained(str(checkpoint))
model.eval()
model.requires_grad_(False)

geometry = model.receptive_field

with sf.SoundFile(str(audio_path)) as wav:
    if wav.samplerate != 16000 or wav.channels != 1:
        raise ValueError("Expected mono 16 kHz")
    audio = wav.read(30 * 16000, dtype="float32")

captured = []

def capture(module, inputs):
    captured.append(inputs[0].detach().cpu().numpy().copy())

handle = model.classifier.register_forward_pre_hook(capture)

times = (np.arange(3000) + 0.5) * 0.01
chunks = []

try:
    with torch.inference_mode():
        for start in (0, 5, 10, 15, 20):
            segment = audio[start * 16000:(start + 10) * 16000]

            waveform = torch.from_numpy(
                np.ascontiguousarray(segment)
            ).reshape(1, 1, -1)

            captured.clear()
            model(waveform)

            assert len(captured) == 1
            x = captured[0][0]
            assert x.shape == (589, 128)

            native_times = (
                start + geometry.start
                + np.arange(len(x)) * geometry.step
                + geometry.duration / 2
            )

            # Compare only where both chunks have native
            # frame centers, without edge extrapolation.
            mask = (
                (times >= native_times[0])
                & (times <= native_times[-1])
            )
            t = times[mask]

            aligned = np.column_stack([
                np.interp(t, native_times, x[:, d])
                for d in range(128)
            ])

            chunks.append((start, t, aligned))

finally:
    handle.remove()

print("\nADJACENT CHUNK CONSISTENCY")
print("=" * 55)

all_differences = []
all_values = []

for (s1, t1, x1), (s2, t2, x2) in zip(chunks[:-1], chunks[1:]):
    common, i1, i2 = np.intersect1d(
        np.round(t1, 6),
        np.round(t2, 6),
        return_indices=True,
    )

    a = x1[i1]
    b = x2[i2]

    if len(common) == 0:
        raise RuntimeError("No shared feature timestamps")

    rmse = np.sqrt(np.mean((a - b) ** 2))
    scale = np.sqrt(np.mean((a ** 2 + b ** 2) / 2))
    normalized_rmse = rmse / max(scale, 1e-12)

    print(
        f"{s1:02d}-{s1+10:02d}s vs "
        f"{s2:02d}-{s2+10:02d}s | "
        f"Frames: {len(common)} | "
        f"RMSE: {rmse:.5f} | "
        f"Relative RMSE: {normalized_rmse:.3f}"
    )

    all_differences.append((a - b).reshape(-1))
    all_values.append(((a ** 2 + b ** 2) / 2).reshape(-1))

pooled_diff = np.concatenate(all_differences)
pooled_power = np.concatenate(all_values)

pooled_rmse = np.sqrt(np.mean(pooled_diff ** 2))
pooled_scale = np.sqrt(np.mean(pooled_power))

print("\nOVERALL")
print("Pooled RMSE:", pooled_rmse)
print(
    "Pooled relative RMSE:",
    pooled_rmse / max(pooled_scale, 1e-12),
)
print("\nBOUNDARY DIAGNOSTIC COMPLETED")
