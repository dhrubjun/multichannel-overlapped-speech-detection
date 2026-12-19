"""Memory-mapped dataset for extended all-pair IPD experiments."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[1]

AUDIT = ROOT / "outputs/dataset_audit/official_es_is"
LABELS = ROOT / "outputs/labels"

M2_DIR = Path(r"D:\DeepLearning_AMI\m2_compact_592")
M3_DIR = Path(r"D:\DeepLearning_AMI\m3_pyannote_128")
IPD_DIR = Path(r"D:\DeepLearning_AMI\ipd_all_pairs_3584")

SEQUENCE_LENGTH = 200
IPD_DIM = 3584

EXPECTED_SPLITS = {
    "train": 72,
    "development": 12,
    "test": 12,
}

EXPECTED_TRAIN_VALID = 12_147_428


def read_official_splits(audit_dir=AUDIT):

    audit_dir = Path(audit_dir)
    splits = {}

    for name, expected in EXPECTED_SPLITS.items():

        path = audit_dir / f"{name}_meetings.txt"

        meetings = [
            line.strip()
            for line in path.read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if line.strip()
            and not line.lstrip().startswith("#")
        ]

        if len(meetings) != expected:
            raise ValueError(f"{name}: incorrect meeting count")

        splits[name] = meetings

    all_meetings = sum(splits.values(), [])

    if len(set(all_meetings)) != 96:
        raise ValueError("Duplicate or missing meeting IDs")

    return splits


def validate_normalization(acoustic, audit_dir=AUDIT):

    audit_dir = Path(audit_dir)
    splits = read_official_splits(audit_dir)

    filenames = {
        "logmel": "m1_logmel_train_stats.npz",
        "pyannote": "m3_pyannote_train_stats.npz",
    }

    path = audit_dir / filenames[acoustic]

    with np.load(path, allow_pickle=False) as data:

        if int(data["count"]) != EXPECTED_TRAIN_VALID:
            raise ValueError("Normalization frame count mismatch")

        if set(data["train_meetings"].tolist()) != set(
            splits["train"]
        ):
            raise ValueError("Normalization provenance mismatch")


class AllPairsDataset(Dataset):

    def __init__(
        self,
        meetings,
        stride,
        acoustic="logmel",
        m2_dir=M2_DIR,
        m3_dir=M3_DIR,
        ipd_dir=IPD_DIR,
        label_dir=LABELS,
        audit_dir=AUDIT,
    ):

        if acoustic not in {"logmel", "pyannote"}:
            raise ValueError("Invalid acoustic feature type")

        if not isinstance(stride, int) or stride < 1:
            raise ValueError("Stride must be a positive integer")

        meetings = list(meetings)

        if not meetings or len(meetings) != len(set(meetings)):
            raise ValueError("Empty or duplicate meeting list")

        self.acoustic = acoustic
        self.stride = stride
        self.sequence_length = SEQUENCE_LENGTH

        self.recordings = []
        self.windows = []

        m2_dir = Path(m2_dir)
        m3_dir = Path(m3_dir)
        ipd_dir = Path(ipd_dir)
        label_dir = Path(label_dir)
        audit_dir = Path(audit_dir)

        if acoustic == "logmel":

            self.acoustic_dim = 80
            source_dim = 592

            stats_path = (
                audit_dir / "m1_logmel_train_stats.npz"
            )

        else:

            self.acoustic_dim = 128
            source_dim = 128

            stats_path = (
                audit_dir / "m3_pyannote_train_stats.npz"
            )

        self.input_features = self.acoustic_dim + IPD_DIM

        with np.load(stats_path, allow_pickle=False) as stats:

            self.mean = stats["mean"].astype(np.float32)
            self.std = stats["std"].astype(np.float32)

        expected_shape = (self.acoustic_dim,)

        if (
            self.mean.shape != expected_shape
            or self.std.shape != expected_shape
        ):
            raise ValueError("Invalid normalization dimensions")

        if (
            not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or np.any(self.std <= 0)
        ):
            raise ValueError("Invalid normalization statistics")

        for meeting in meetings:

            if acoustic == "logmel":
                acoustic_path = (
                    m2_dir / f"{meeting}_m2_592.npy"
                )
            else:
                acoustic_path = (
                    m3_dir / f"{meeting}_m3_128.npy"
                )

            ipd_path = ipd_dir / f"{meeting}_ipd_3584.npy"

            label_path = (
                label_dir / f"{meeting}_frame_labels.npz"
            )

            acoustic_features = np.load(
                acoustic_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            ipd_features = np.load(
                ipd_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            with np.load(label_path, allow_pickle=False) as data:

                labels = data["labels"].astype(np.int64)
                mask = data["valid_mask"].astype(bool)
                times = data["frame_times"]

            n = len(labels)

            if n < 1:
                raise ValueError(f"{meeting}: empty recording")

            if labels.shape != (n,) or mask.shape != (n,):
                raise ValueError(f"{meeting}: invalid label shape")

            if not np.isin(labels[mask], [0, 1, 2]).all():
                raise ValueError(f"{meeting}: invalid class label")

            if acoustic_features.shape != (n, source_dim):
                raise ValueError(
                    f"{meeting}: acoustic feature mismatch"
                )

            if ipd_features.shape != (n, IPD_DIM):
                raise ValueError(
                    f"{meeting}: IPD feature mismatch"
                )

            if (
                acoustic_features.dtype != np.float32
                or ipd_features.dtype != np.float32
            ):
                raise ValueError(f"{meeting}: expected float32")

            expected_times = (
                np.arange(n, dtype=np.float64) + 0.5
            ) * 0.01

            if (
                times.shape != (n,)
                or not np.allclose(
                    times,
                    expected_times,
                    rtol=0,
                    atol=1e-9,
                )
            ):
                raise ValueError(f"{meeting}: timestamp mismatch")

            recording_index = len(self.recordings)

            self.recordings.append(
                (
                    meeting,
                    acoustic_features,
                    ipd_features,
                    labels,
                    mask,
                )
            )

            # Preserve the original M2/M3/M4 window policy.
            for start in range(0, n, stride):

                self.windows.append(
                    (recording_index, start)
                )

    def __len__(self):

        return len(self.windows)

    def __getitem__(self, index):

        recording_index, start = self.windows[index]

        meeting, acoustic, ipd, labels, mask = (
            self.recordings[recording_index]
        )

        end = min(
            start + self.sequence_length,
            len(labels),
        )

        available = end - start

        # Allocate only one sequence, not a full meeting.
        x = np.zeros(
            (self.sequence_length, self.input_features),
            dtype=np.float32,
        )

        y = np.full(
            self.sequence_length,
            -100,
            dtype=np.int64,
        )

        valid = np.zeros(
            self.sequence_length,
            dtype=bool,
        )

        # Extract and normalize only acoustic features.
        x[:available, :self.acoustic_dim] = (
            acoustic[start:end, :self.acoustic_dim]
            - self.mean
        ) / self.std

        # IPD features retain their original scaling.
        x[:available, self.acoustic_dim:] = ipd[start:end]

        y[:available] = labels[start:end]
        valid[:available] = mask[start:end]

        return {
            "features": torch.from_numpy(x),
            "labels": torch.from_numpy(y),
            "valid_mask": torch.from_numpy(valid),
            "meeting": meeting,
            "start_frame": start,
        }


