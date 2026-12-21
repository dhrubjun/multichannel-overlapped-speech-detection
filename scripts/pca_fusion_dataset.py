"""Memory-mapped Pyannote and PCA-IPD dataset for fusion experiments."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.all_pairs_dataset import (
    ROOT,
    AUDIT,
    LABELS,
    SEQUENCE_LENGTH,
    read_official_splits,
    validate_normalization,
)

from scripts.fit_ipd_pca import sha256_file


M3_DIR = Path(r"C:\DeepLearning_AMI\m3_pyannote_128")
PCA_DIR = Path(r"C:\DeepLearning_AMI\ipd_pca_512")

REFERENCE_REPORT = (
    ROOT / "docs/results/ipd_pca_512_fit_report.json"
)

ACOUSTIC_DIM = 128
SPATIAL_DIM = 512
INPUT_DIM = ACOUSTIC_DIM + SPATIAL_DIM

EXPECTED_VALID = {
    "train": 12_147_428,
    "development": 1_920_947,
    "test": 2_270_411,
}

EXPECTED_WINDOWS = {
    "train": 126_727,
    "development": 9_951,
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def load_normalization(audit_dir):

    path = (
        Path(audit_dir)
        / "m3_pyannote_train_stats.npz"
    )

    with np.load(path, allow_pickle=False) as data:

        mean = data["mean"].astype(np.float32)
        std = data["std"].astype(np.float32)

    require(
        mean.shape == (ACOUSTIC_DIM,)
        and std.shape == (ACOUSTIC_DIM,),
        "Invalid Pyannote normalization dimensions",
    )

    require(
        np.isfinite(mean).all()
        and np.isfinite(std).all()
        and np.all(std > 0),
        "Invalid Pyannote normalization statistics",
    )

    return mean, std


def validate_feature_array(
    array,
    frames,
    dimensions,
    name,
):

    require(
        array.shape == (frames, dimensions),
        f"{name}: feature shape mismatch: {array.shape}",
    )

    require(
        array.dtype == np.float32,
        f"{name}: expected float32",
    )


def validate_pca_metadata(
    metadata,
    meeting,
    split,
    frames,
    valid_frames,
    expected_hash,
    label_path,
):

    expected = {
        "meeting": meeting,
        "split": split,
        "n_frames": frames,
        "valid_frames": valid_frames,
        "input_dimensions": 3584,
        "n_features": SPATIAL_DIM,
        "dtype": "float32",
        "sample_rate": 16000,
        "hop_samples": 160,
        "frame_step_seconds": 0.01,
        "frame_alignment": "original_frame_order",
        "transformation": "centered_pca",
        "whiten": False,
        "pca_sha256": expected_hash,
        "complete_meeting": True,
    }

    for key, value in expected.items():

        require(
            metadata.get(key) == value,
            f"{meeting}: PCA metadata mismatch: {key}",
        )

    signature = metadata.get("source_signature", {})

    require(
        signature.get("label_sha256")
        == sha256_file(label_path),
        f"{meeting}: label SHA256 mismatch",
    )

    digest = metadata.get("output_sha256", "")

    require(
        isinstance(digest, str)
        and len(digest) == 64
        and all(c in "0123456789abcdef" for c in digest),
        f"{meeting}: invalid output SHA256",
    )


class PCAFusionDataset(Dataset):

    """Return normalized Pyannote + unscaled PCA-IPD windows."""

    def __init__(
        self,
        meetings,
        stride,
        split,
        m3_dir=M3_DIR,
        pca_dir=PCA_DIR,
        label_dir=LABELS,
        audit_dir=AUDIT,
        reference_report=REFERENCE_REPORT,
        verify_hashes=False,
    ):

        require(
            split in EXPECTED_VALID,
            f"Unknown split: {split}",
        )

        require(
            isinstance(stride, int) and stride > 0,
            "Stride must be a positive integer",
        )

        meetings = list(meetings)

        require(
            meetings
            and len(meetings) == len(set(meetings)),
            "Empty or duplicate meeting list",
        )

        splits = read_official_splits(audit_dir)

        require(
            set(meetings).issubset(set(splits[split])),
            "Meeting outside requested official partition",
        )

        validate_normalization("pyannote", audit_dir)

        self.mean, self.std = load_normalization(audit_dir)

        report = read_json(reference_report)

        require(
            report["input_dimensions"] == 3584
            and report["output_dimensions"] == SPATIAL_DIM
            and report["whiten"] is False,
            "Unexpected PCA configuration",
        )

        require(
            report["development_frames_used"] == 0
            and report["test_frames_used"] == 0
            and set(report["train_meetings"])
            == set(splits["train"]),
            "Invalid PCA training provenance",
        )

        self.pca_hash = report["artifact_sha256"][
            "pca_parameters.npz"
        ]

        self.split = split
        self.stride = stride
        self.sequence_length = SEQUENCE_LENGTH
        self.acoustic_dim = ACOUSTIC_DIM
        self.spatial_dim = SPATIAL_DIM
        self.input_features = INPUT_DIM

        self.recordings = []
        self.windows = []

        self.total_frames = 0
        self.total_valid_frames = 0

        m3_dir = Path(m3_dir)
        pca_dir = Path(pca_dir)
        label_dir = Path(label_dir)

        for meeting in meetings:

            m3_path = (
                m3_dir / f"{meeting}_m3_128.npy"
            )

            pca_path = (
                pca_dir / f"{meeting}_ipd_pca_512.npy"
            )

            metadata_path = pca_path.with_suffix(".json")

            label_path = (
                label_dir / f"{meeting}_frame_labels.npz"
            )

            with np.load(
                label_path,
                allow_pickle=False,
            ) as data:

                raw_labels = data["labels"]
                raw_mask = data["valid_mask"]
                times = data["frame_times"]

            n = len(raw_labels)

            require(
                n > 0
                and raw_labels.shape == (n,)
                and raw_mask.shape == (n,),
                f"{meeting}: invalid label or mask shape",
            )

            require(
                np.issubdtype(raw_labels.dtype, np.integer),
                f"{meeting}: labels must be integers",
            )

            require(
                np.isin(raw_mask, [0, 1]).all(),
                f"{meeting}: invalid binary mask",
            )

            labels = raw_labels.astype(np.int64)
            mask = raw_mask.astype(bool)

            require(
                np.isin(labels[mask], [0, 1, 2]).all(),
                f"{meeting}: invalid class label",
            )

            expected_times = (
                np.arange(n, dtype=np.float64) + 0.5
            ) * 0.01

            require(
                times.shape == (n,)
                and np.allclose(
                    times,
                    expected_times,
                    rtol=0,
                    atol=1e-9,
                ),
                f"{meeting}: timestamp mismatch",
            )

            valid_frames = int(mask.sum())

            metadata = read_json(metadata_path)

            validate_pca_metadata(
                metadata,
                meeting,
                split,
                n,
                valid_frames,
                self.pca_hash,
                label_path,
            )

            if verify_hashes:

                require(
                    sha256_file(pca_path)
                    == metadata["output_sha256"],
                    f"{meeting}: PCA output SHA256 mismatch",
                )

            acoustic = np.load(
                m3_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            spatial = np.load(
                pca_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            validate_feature_array(
                acoustic, n, ACOUSTIC_DIM, meeting
            )

            validate_feature_array(
                spatial, n, SPATIAL_DIM, meeting
            )

            recording_index = len(self.recordings)

            self.recordings.append(
                (
                    meeting,
                    acoustic,
                    spatial,
                    labels,
                    mask,
                )
            )

            self.windows.extend(
                (recording_index, start)
                for start in range(0, n, stride)
            )

            self.total_frames += n
            self.total_valid_frames += valid_frames

        # Validate counts when using a complete partition.
        if set(meetings) == set(splits[split]):

            require(
                self.total_valid_frames
                == EXPECTED_VALID[split],
                f"{split}: valid-frame count mismatch",
            )

            expected_stride = (
                100 if split == "train" else 200
            )

            if (
                split in EXPECTED_WINDOWS
                and stride == expected_stride
            ):

                require(
                    len(self.windows)
                    == EXPECTED_WINDOWS[split],
                    f"{split}: sequence count mismatch",
                )

    def __len__(self):

        return len(self.windows)

    def __getitem__(self, index):

        recording_index, start = self.windows[index]

        meeting, acoustic, spatial, labels, mask = (
            self.recordings[recording_index]
        )

        end = min(
            start + self.sequence_length,
            len(labels),
        )

        available = end - start

        x = np.zeros(
            (self.sequence_length, INPUT_DIM),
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

        # Reuse the original Pyannote normalization.
        x[:available, :ACOUSTIC_DIM] = (
            acoustic[start:end] - self.mean
        ) / self.std

        # PCA features remain centered but not whitened.
        x[:available, ACOUSTIC_DIM:] = spatial[start:end]

        require(
            np.isfinite(x[:available]).all(),
            f"{meeting}: non-finite feature window",
        )

        y[:available] = labels[start:end]
        valid[:available] = mask[start:end]

        return {
            "features": torch.from_numpy(x),
            "labels": torch.from_numpy(y),
            "valid_mask": torch.from_numpy(valid),
            "meeting": meeting,
            "start_frame": start,
        }


def build_dataset(
    split,
    stride=None,
    audit_dir=AUDIT,
    **kwargs,
):

    splits = read_official_splits(audit_dir)

    require(
        split in splits,
        f"Unknown split: {split}",
    )

    if stride is None:

        stride = 100 if split == "train" else 200

    return PCAFusionDataset(
        meetings=splits[split],
        stride=stride,
        split=split,
        audit_dir=audit_dir,
        **kwargs,
    )
