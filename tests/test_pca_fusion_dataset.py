"""Unit tests for the common PCA fusion dataset."""

import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.fit_ipd_pca import sha256_file

from scripts.pca_fusion_dataset import (
    PCAFusionDataset,
)


class TestPCAFusionDataset(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.m3_dir = self.root / "m3"
        self.pca_dir = self.root / "pca"
        self.label_dir = self.root / "labels"
        self.audit_dir = self.root / "audit"

        for directory in (
            self.m3_dir,
            self.pca_dir,
            self.label_dir,
            self.audit_dir,
        ):

            directory.mkdir()

        self.meeting = "TEST001"
        self.n = 250
        self.pca_hash = "a" * 64

        self.splits = {
            "train": ["TEST001", "TEST002"],
            "development": ["DEV001"],
            "test": ["EVAL001"],
        }

        self.split_patch = patch(
            "scripts.pca_fusion_dataset.read_official_splits",
            return_value=self.splits,
        )

        self.normalization_patch = patch(
            "scripts.pca_fusion_dataset.validate_normalization",
        )

        self.split_patch.start()
        self.normalization_patch.start()

        self.addCleanup(self.split_patch.stop)
        self.addCleanup(self.normalization_patch.stop)

        self.acoustic = np.full(
            (self.n, 128),
            5.0,
            dtype=np.float32,
        )

        self.spatial = np.full(
            (self.n, 512),
            2.5,
            dtype=np.float32,
        )

        self.labels = (
            np.arange(self.n) % 3
        ).astype(np.int64)

        self.mask = np.ones(
            self.n,
            dtype=bool,
        )

        self.mask[10:20] = False

        self.times = (
            np.arange(self.n, dtype=np.float64) + 0.5
        ) * 0.01

        self.m3_path = (
            self.m3_dir / "TEST001_m3_128.npy"
        )

        self.pca_path = (
            self.pca_dir / "TEST001_ipd_pca_512.npy"
        )

        self.metadata_path = (
            self.pca_path.with_suffix(".json")
        )

        self.label_path = (
            self.label_dir / "TEST001_frame_labels.npz"
        )

        np.save(self.m3_path, self.acoustic)
        np.save(self.pca_path, self.spatial)

        self.save_labels()

        self.metadata = {
            "meeting": self.meeting,
            "split": "train",
            "n_frames": self.n,
            "valid_frames": int(self.mask.sum()),
            "input_dimensions": 3584,
            "n_features": 512,
            "dtype": "float32",
            "sample_rate": 16000,
            "hop_samples": 160,
            "frame_step_seconds": 0.01,
            "frame_alignment": "original_frame_order",
            "transformation": "centered_pca",
            "whiten": False,
            "pca_sha256": self.pca_hash,
            "complete_meeting": True,
            "source_signature": {
                "label_sha256": sha256_file(
                    self.label_path
                ),
            },
            "output_sha256": sha256_file(
                self.pca_path
            ),
        }

        self.save_metadata()

        self.stats_path = (
            self.audit_dir
            / "m3_pyannote_train_stats.npz"
        )

        np.savez(
            self.stats_path,
            mean=np.ones(128, dtype=np.float32),
            std=np.full(
                128, 2.0, dtype=np.float32
            ),
        )

        self.report_path = self.root / "report.json"

        self.report = {
            "input_dimensions": 3584,
            "output_dimensions": 512,
            "whiten": False,
            "development_frames_used": 0,
            "test_frames_used": 0,
            "train_meetings": self.splits["train"],
            "artifact_sha256": {
                "pca_parameters.npz": self.pca_hash,
            },
        }

        self.save_report()

    def tearDown(self):

        self.temp.cleanup()

    def save_labels(self):

        np.savez(
            self.label_path,
            labels=self.labels,
            valid_mask=self.mask,
            frame_times=self.times,
        )

    def save_metadata(self):

        self.metadata_path.write_text(
            json.dumps(self.metadata),
            encoding="utf-8",
        )

    def save_report(self):

        self.report_path.write_text(
            json.dumps(self.report),
            encoding="utf-8",
        )

    def dataset(self, **kwargs):

        options = {
            "meetings": [self.meeting],
            "stride": 100,
            "split": "train",
            "m3_dir": self.m3_dir,
            "pca_dir": self.pca_dir,
            "label_dir": self.label_dir,
            "audit_dir": self.audit_dir,
            "reference_report": self.report_path,
        }

        options.update(kwargs)

        return PCAFusionDataset(**options)

    def test_feature_shape_and_dtype(self):

        sample = self.dataset()[0]

        self.assertEqual(
            sample["features"].shape,
            (200, 640),
        )

        self.assertEqual(
            sample["features"].dtype,
            torch.float32,
        )

        self.assertEqual(
            sample["labels"].dtype,
            torch.int64,
        )

        self.assertEqual(
            sample["valid_mask"].dtype,
            torch.bool,
        )

    def test_pyannote_normalization(self):

        x = self.dataset()[0]["features"]

        torch.testing.assert_close(
            x[:, :128],
            torch.full((200, 128), 2.0),
        )

    def test_pca_features_unchanged(self):

        x = self.dataset()[0]["features"]

        torch.testing.assert_close(
            x[:, 128:],
            torch.full((200, 512), 2.5),
        )

    def test_original_labels_and_mask(self):

        sample = self.dataset()[0]

        np.testing.assert_array_equal(
            sample["labels"].numpy(),
            self.labels[:200],
        )

        np.testing.assert_array_equal(
            sample["valid_mask"].numpy(),
            self.mask[:200],
        )

    def test_training_stride(self):

        dataset = self.dataset()

        self.assertEqual(len(dataset), 3)

        self.assertEqual(
            [dataset[i]["start_frame"] for i in range(3)],
            [0, 100, 200],
        )

    def test_nonoverlapping_stride(self):

        dataset = self.dataset(stride=200)

        self.assertEqual(len(dataset), 2)

        self.assertEqual(
            dataset[1]["start_frame"],
            200,
        )

    def test_final_window_padding(self):

        sample = self.dataset()[2]

        self.assertTrue(
            torch.all(sample["features"][50:] == 0)
        )

        self.assertTrue(
            torch.all(sample["labels"][50:] == -100)
        )

        self.assertFalse(
            sample["valid_mask"][50:].any()
        )

        self.assertEqual(
            int(sample["valid_mask"].sum()),
            50,
        )

    def test_memory_mapping(self):

        dataset = self.dataset()

        _, acoustic, spatial, _, _ = (
            dataset.recordings[0]
        )

        self.assertIsInstance(acoustic, np.memmap)
        self.assertIsInstance(spatial, np.memmap)

    def test_reject_frame_mismatch(self):

        np.save(
            self.pca_path,
            self.spatial[:-1],
        )

        with self.assertRaises(ValueError):

            self.dataset()

    def test_reject_wrong_dtype(self):

        np.save(
            self.m3_path,
            self.acoustic.astype(np.float64),
        )

        with self.assertRaises(ValueError):

            self.dataset()

    def test_reject_invalid_timestamps(self):

        self.times[10] += 0.01
        self.save_labels()

        with self.assertRaisesRegex(
            ValueError,
            "timestamp mismatch",
        ):

            self.dataset()

    def test_reject_nonbinary_mask(self):

        self.mask = self.mask.astype(np.int64)
        self.mask[0] = 2
        self.save_labels()

        with self.assertRaisesRegex(
            ValueError,
            "invalid binary mask",
        ):

            self.dataset()

    def test_reject_changed_labels(self):

        self.labels[0] = 2
        self.save_labels()

        with self.assertRaisesRegex(
            ValueError,
            "label SHA256 mismatch",
        ):

            self.dataset()

    def test_reject_changed_pca_hash(self):

        self.metadata["pca_sha256"] = "b" * 64
        self.save_metadata()

        with self.assertRaises(ValueError):

            self.dataset()

    def test_reject_wrong_partition(self):

        with self.assertRaises(ValueError):

            self.dataset(split="development")

    def test_reject_pca_data_leakage(self):

        self.report["test_frames_used"] = 1
        self.save_report()

        with self.assertRaises(ValueError):

            self.dataset()

    def test_reject_invalid_normalization(self):

        np.savez(
            self.stats_path,
            mean=np.zeros(128, dtype=np.float32),
            std=np.zeros(128, dtype=np.float32),
        )

        with self.assertRaises(ValueError):

            self.dataset()

    def test_reject_nonfinite_window(self):

        self.spatial[5, 10] = np.nan

        np.save(
            self.pca_path,
            self.spatial,
        )

        dataset = self.dataset()

        with self.assertRaises(ValueError):

            dataset[0]

    def test_verify_output_hash(self):

        dataset = self.dataset(
            verify_hashes=True
        )

        self.assertEqual(len(dataset), 3)

    def test_reject_corrupted_output_hash(self):

        self.spatial[0, 0] += 1.0

        np.save(
            self.pca_path,
            self.spatial,
        )

        with self.assertRaisesRegex(
            ValueError,
            "output SHA256 mismatch",
        ):

            self.dataset(verify_hashes=True)


if __name__ == "__main__":

    unittest.main()
