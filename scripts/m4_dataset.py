"""Load Pyannote + IPD features for M4, without duplicating arrays."""

import numpy as np
import torch

from scripts.train_m3_pyannote import (
    M3PyannoteDataset,
    ROOT,
)

M2_DIR = ROOT / "outputs/features/m2_compact_592"


class M4Dataset(M3PyannoteDataset):
    """128 normalized Pyannote + 512 original M2 IPD features."""

    def __init__(self, meetings, stride):
        # Reuse M3's official labels, masks, frame windows,
        # timestamp validation and Pyannote normalization.
        super().__init__(meetings, stride)

        self.m2_recordings = []

        for meeting, m3, _, _ in self.recordings:
            path = M2_DIR / f"{meeting}_m2_592.npy"

            m2 = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False,
            )

            if m2.shape != (len(m3), 592):
                raise ValueError(
                    f"{meeting}: M2/M3 frame mismatch"
                )

            if m2.dtype != np.float32:
                raise ValueError(
                    f"{meeting}: M2 must be float32"
                )

            self.m2_recordings.append(m2)

    def __getitem__(self, index):
        # Returns normalized 128-D Pyannote features,
        # labels, mask, meeting name and start frame.
        sample = super().__getitem__(index)

        recording_index, start = self.windows[index]

        m2 = self.m2_recordings[recording_index]

        available = min(
            self.sequence_length,
            len(m2) - start,
        )

        # Allocate padded IPD window.
        ipd = np.zeros(
            (self.sequence_length, 512),
            dtype=np.float32,
        )

        # M2 layout: [80 log-Mel | 512 IPD].
        # Preserve M2's original IPD scaling.
        if available > 0:
            ipd[:available] = m2[
                start:start + available,
                80:592,
            ]

        combined = torch.cat(
            (
                sample["features"],
                torch.from_numpy(ipd),
            ),
            dim=1,
        )

        if combined.shape != (200, 640):
            raise ValueError(
                f"Unexpected M4 shape: {combined.shape}"
            )

        sample["features"] = combined.contiguous()

        return sample
