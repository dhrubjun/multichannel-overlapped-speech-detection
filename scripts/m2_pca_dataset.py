"""Memory-mapped Log-Mel and PCA-IPD dataset for M2-PCA."""

import csv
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

from scripts.pca_fusion_dataset import (
    PCA_DIR,
    REFERENCE_REPORT,
    EXPECTED_VALID,
    EXPECTED_WINDOWS,
    require,
    read_json,
    validate_feature_array,
    validate_pca_metadata,
)

from scripts.fit_ipd_pca import sha256_file


LOGMEL_DIR = Path(r"C:\DeepLearning_AMI\logmel_80")

LOGMEL_AUDIT = (
    ROOT / "docs/results/m2_pca_logmel_audit.csv"
)

ACOUSTIC_DIM = 80
SPATIAL_DIM = 512
INPUT_DIM = ACOUSTIC_DIM + SPATIAL_DIM


def valid_digest(value):

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def load_logmel_audit(path, splits):

    with Path(path).open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        rows = list(csv.DictReader(handle))

    expected = {
        meeting: split
        for split, meetings in splits.items()
        for meeting in meetings
    }

    require(
        len(rows) == len(expected),
        "Incomplete Log-Mel migration audit",
    )

    result = {}

    for row in rows:

        meeting = row["meeting"]

        require(
            meeting in expected
            and meeting not in result,
            f"Unexpected or duplicate meeting: {meeting}",
        )

        require(
            row["split"] == expected[meeting],
            f"{meeting}: incorrect audit partition",
        )

        require(
            row["status"] in (
                "extracted",
                "validated_existing",
            )
            and row["exact_match"] == "True",
            f"{meeting}: Log-Mel migration failed",
        )

        require(
            int(row["dimensions"]) == ACOUSTIC_DIM
            and row["dtype"] == "float32",
            f"{meeting}: invalid audited feature dimensions",
        )

        require(
            0 <= int(row["valid_frames"])
            <= int(row["frames"])
            and int(row["frames"]) > 0,
            f"{meeting}: invalid audited frame count",
        )

        require(
            valid_digest(row["output_sha256"])
            and valid_digest(row["label_sha256"]),
            f"{meeting}: invalid artifact SHA256",
        )

        result[meeting] = row

    require(
        set(result) == set(expected),
        "Log-Mel audit meeting coverage mismatch",
    )

    return result


def load_logmel_normalization(audit_dir):

    path = (
        Path(audit_dir)
        / "m1_logmel_train_stats.npz"
    )

    with np.load(path, allow_pickle=False) as data:

        mean = data["mean"].astype(np.float32)
        std = data["std"].astype(np.float32)

    require(
        mean.shape == (ACOUSTIC_DIM,)
        and std.shape == (ACOUSTIC_DIM,),
        "Incorrect Log-Mel normalization dimensions",
    )

    require(
        np.isfinite(mean).all()
        and np.isfinite(std).all()
        and np.all(std > 0),
        "Invalid Log-Mel normalization statistics",
    )

    return mean, std


class M2PCADataset(Dataset):

    def __init__(
        self,
        meetings,
        stride,
        split,
        logmel_dir=LOGMEL_DIR,
        pca_dir=PCA_DIR,
        label_dir=LABELS,
        audit_dir=AUDIT,
        reference_report=REFERENCE_REPORT,
        logmel_audit=LOGMEL_AUDIT,
        verify_hashes=False,
    ):

        require(
            split in EXPECTED_VALID,
            f"Invalid partition: {split}",
        )

        require(
            isinstance(stride, int) and stride > 0,
            "Stride must be positive",
        )

        meetings = list(meetings)

        require(
            bool(meetings)
            and len(meetings) == len(set(meetings)),
            "Empty or duplicate meeting list",
        )

        splits = read_official_splits(audit_dir)

        require(
            set(meetings).issubset(set(splits[split])),
            "Meeting outside requested official partition",
        )

        validate_normalization(
            "logmel",
            audit_dir,
        )

        self.mean, self.std = load_logmel_normalization(
            audit_dir
        )

        migration = load_logmel_audit(
            logmel_audit,
            splits,
        )

        report = read_json(reference_report)

        require(
            report["input_dimensions"] == 3584
            and report["output_dimensions"] == 512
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

        require(
            valid_digest(self.pca_hash),
            "Invalid PCA parameter SHA256",
        )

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

        logmel_dir = Path(logmel_dir)
        pca_dir = Path(pca_dir)
        label_dir = Path(label_dir)

        for meeting in meetings:

            logmel_path = (
                logmel_dir / f"{meeting}_logmel_80.npy"
            )

            pca_path = (
                pca_dir / f"{meeting}_ipd_pca_512.npy"
            )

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

            frames = len(raw_labels)

            require(
                frames > 0
                and raw_labels.shape == (frames,)
                and raw_mask.shape == (frames,),
                f"{meeting}: invalid label or mask shape",
            )

            require(
                np.issubdtype(
                    raw_labels.dtype,
                    np.integer,
                ),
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
                f"{meeting}: invalid class labels",
            )

            expected_times = (
                np.arange(
                    frames,
                    dtype=np.float64,
                ) + 0.5
            ) * 0.01

            require(
                times.shape == (frames,)
                and np.allclose(
                    times,
                    expected_times,
                    rtol=0,
                    atol=1e-9,
                ),
                f"{meeting}: frame timestamp mismatch",
            )

            valid_frames = int(mask.sum())

            metadata = read_json(
                pca_path.with_suffix(".json")
            )

            validate_pca_metadata(
                metadata,
                meeting,
                split,
                frames,
                valid_frames,
                self.pca_hash,
                label_path,
            )

            row = migration[meeting]

            require(
                int(row["frames"]) == frames
                and int(row["valid_frames"]) == valid_frames,
                f"{meeting}: Log-Mel audit alignment mismatch",
            )

            require(
                row["label_sha256"]
                == metadata["source_signature"]["label_sha256"],
                f"{meeting}: Log-Mel label SHA256 mismatch",
            )

            require(
                logmel_path.stat().st_size
                == int(row["bytes"]),
                f"{meeting}: Log-Mel file size mismatch",
            )

            if verify_hashes:

                require(
                    sha256_file(logmel_path)
                    == row["output_sha256"],
                    f"{meeting}: Log-Mel SHA256 mismatch",
                )

                require(
                    sha256_file(pca_path)
                    == metadata["output_sha256"],
                    f"{meeting}: PCA-IPD SHA256 mismatch",
                )

            acoustic = np.load(
                logmel_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            spatial = np.load(
                pca_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            validate_feature_array(
                acoustic,
                frames,
                ACOUSTIC_DIM,
                meeting,
            )

            validate_feature_array(
                spatial,
                frames,
                SPATIAL_DIM,
                meeting,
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
                for start in range(0, frames, stride)
            )

            self.total_frames += frames
            self.total_valid_frames += valid_frames

        if set(meetings) == set(splits[split]):

            require(
                self.total_valid_frames
                == EXPECTED_VALID[split],
                f"{split}: unexpected valid-frame count",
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
                    f"{split}: unexpected sequence count",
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

        x[:available, :ACOUSTIC_DIM] = (
            acoustic[start:end] - self.mean
        ) / self.std

        x[:available, ACOUSTIC_DIM:] = (
            spatial[start:end]
        )

        require(
            np.isfinite(x[:available]).all(),
            f"{meeting}: nonfinite feature window",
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
        f"Invalid partition: {split}",
    )

    if stride is None:

        stride = (
            100 if split == "train" else 200
        )

    return M2PCADataset(
        meetings=splits[split],
        stride=stride,
        split=split,
        audit_dir=audit_dir,
        **kwargs,
    )
