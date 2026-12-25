"""Unit tests for the M2-PCA dataset."""

import csv
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.fit_ipd_pca import sha256_file

from scripts.m2_pca_dataset import (
    M2PCADataset,
    load_logmel_normalization,
)

from src.models.tcn import SpeechTCN


class TestM2PCADataset(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.addCleanup(self.temp.cleanup)

        self.meeting = "ES_TEST"
        self.frames = 250

        self.splits = {
            "train": ["ES_TEST", "ES_OTHER"],
            "development": ["ES_DEV"],
            "test": ["ES_EVAL"],
        }

        self.logmel_dir = self.root / "logmel"
        self.pca_dir = self.root / "pca"
        self.label_dir = self.root / "labels"
        self.audit_dir = self.root / "audit"

        for directory in (
            self.logmel_dir,
            self.pca_dir,
            self.label_dir,
            self.audit_dir,
        ):

            directory.mkdir()

        self.logmel = np.full(
            (self.frames, 80),
            5.0,
            dtype=np.float32,
        )

        self.pca = np.full(
            (self.frames, 512),
            2.5,
            dtype=np.float32,
        )

        self.labels = (
            np.arange(self.frames) % 3
        ).astype(np.int64)

        self.mask = np.ones(
            self.frames,
            dtype=bool,
        )

        self.mask[10:20] = False

        self.times = (
            np.arange(self.frames, dtype=np.float64)
            + 0.5
        ) * 0.01

        self.logmel_path = (
            self.logmel_dir
            / f"{self.meeting}_logmel_80.npy"
        )

        self.pca_path = (
            self.pca_dir
            / f"{self.meeting}_ipd_pca_512.npy"
        )

        self.label_path = (
            self.label_dir
            / f"{self.meeting}_frame_labels.npz"
        )

        self.stats_path = (
            self.audit_dir
            / "m1_logmel_train_stats.npz"
        )

        self.report_path = self.root / "report.json"
        self.migration_path = self.root / "migration.csv"

        np.save(self.logmel_path, self.logmel)
        np.save(self.pca_path, self.pca)

        self.save_labels()

        self.pca_hash = "a" * 64

        np.savez(
            self.stats_path,
            mean=np.ones(80, dtype=np.float32),
            std=np.full(80, 2.0, dtype=np.float32),
        )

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

        self.metadata = {
            "meeting": self.meeting,
            "split": "train",
            "n_frames": self.frames,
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

        self.rows = []

        for split, meetings in self.splits.items():

            for meeting in meetings:

                self.rows.append({
                    "meeting": meeting,
                    "split": split,
                    "status": "extracted",
                    "frames": self.frames,
                    "valid_frames": int(self.mask.sum()),
                    "dimensions": 80,
                    "dtype": "float32",
                    "exact_match": "True",
                    "output_sha256": sha256_file(
                        self.logmel_path
                    ),
                    "label_sha256": sha256_file(
                        self.label_path
                    ),
                    "bytes": self.logmel_path.stat().st_size,
                })

        self.save_migration()

        p1 = patch(
            "scripts.m2_pca_dataset.read_official_splits",
            return_value=self.splits,
        )

        p2 = patch(
            "scripts.m2_pca_dataset.validate_normalization",
        )

        p1.start()
        p2.start()

        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)

    def save_labels(self):

        np.savez(
            self.label_path,
            labels=self.labels,
            valid_mask=self.mask,
            frame_times=self.times,
        )

    def save_report(self):

        self.report_path.write_text(
            json.dumps(self.report),
            encoding="utf-8",
        )

    def save_metadata(self):

        self.pca_path.with_suffix(".json").write_text(
            json.dumps(self.metadata),
            encoding="utf-8",
        )

    def save_migration(self):

        with self.migration_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:

            writer = csv.DictWriter(
                handle,
                fieldnames=list(self.rows[0]),
            )

            writer.writeheader()
            writer.writerows(self.rows)

    def dataset(self, **kwargs):

        options = {
            "meetings": [self.meeting],
            "stride": 100,
            "split": "train",
            "logmel_dir": self.logmel_dir,
            "pca_dir": self.pca_dir,
            "label_dir": self.label_dir,
            "audit_dir": self.audit_dir,
            "reference_report": self.report_path,
            "logmel_audit": self.migration_path,
        }

        options.update(kwargs)

        return M2PCADataset(**options)

    def test_feature_shape(self):

        sample = self.dataset()[0]

        self.assertEqual(
            sample["features"].shape,
            (200, 592),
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

    def test_logmel_normalization(self):

        sample = self.dataset()[0]

        torch.testing.assert_close(
            sample["features"][:, :80],
            torch.full((200, 80), 2.0),
        )

    def test_pca_unchanged(self):

        sample = self.dataset()[0]

        torch.testing.assert_close(
            sample["features"][:, 80:],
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

    def test_window_stride(self):

        dataset = self.dataset()

        self.assertEqual(len(dataset), 3)

        self.assertEqual(
            [
                dataset[i]["start_frame"]
                for i in range(len(dataset))
            ],
            [0, 100, 200],
        )

    def test_padding(self):

        sample = self.dataset()[2]

        self.assertTrue(
            torch.all(
                sample["features"][50:] == 0
            )
        )

        self.assertTrue(
            torch.all(
                sample["labels"][50:] == -100
            )
        )

        self.assertFalse(
            sample["valid_mask"][50:].any()
        )

    def test_memory_mapping(self):

        dataset = self.dataset()

        _, logmel, pca, _, _ = dataset.recordings[0]

        self.assertIsInstance(logmel, np.memmap)
        self.assertIsInstance(pca, np.memmap)

    def test_reject_wrong_partition(self):

        with self.assertRaises(ValueError):

            self.dataset(split="development")

    def test_reject_invalid_normalization(self):

        np.savez(
            self.stats_path,
            mean=np.zeros(80, dtype=np.float32),
            std=np.zeros(80, dtype=np.float32),
        )

        with self.assertRaises(ValueError):

            load_logmel_normalization(self.audit_dir)

    def test_reject_failed_migration(self):

        self.rows[0]["exact_match"] = "False"

        self.save_migration()

        with self.assertRaises(ValueError):

            self.dataset()

    def test_reject_missing_audit_meeting(self):

        self.rows.pop()

        self.save_migration()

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

    def test_reject_pca_leakage(self):

        self.report["test_frames_used"] = 1

        self.save_report()

        with self.assertRaises(ValueError):

            self.dataset()

    def test_reject_pca_hash_mismatch(self):

        self.metadata["pca_sha256"] = "b" * 64

        self.save_metadata()

        with self.assertRaises(ValueError):

            self.dataset()

    def test_reject_frame_mismatch(self):

        np.save(
            self.pca_path,
            self.pca[:-1],
        )

        with self.assertRaises(ValueError):

            self.dataset()

    def test_verify_feature_hashes(self):

        dataset = self.dataset(
            verify_hashes=True
        )

        self.assertEqual(len(dataset), 3)

    def test_reject_corrupted_logmel(self):

        self.logmel[0, 0] += 1.0

        np.save(
            self.logmel_path,
            self.logmel,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Log-Mel SHA256 mismatch",
        ):

            self.dataset(verify_hashes=True)

    def test_reject_nonfinite_features(self):

        self.pca[0, 0] = np.nan

        np.save(
            self.pca_path,
            self.pca,
        )

        dataset = self.dataset()

        with self.assertRaises(ValueError):

            dataset[0]

    def test_model_parameters_and_output(self):

        model = SpeechTCN(
            input_features=592
        ).eval()

        parameters = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        self.assertEqual(parameters, 161667)
        self.assertEqual(model.receptive_field, 125)

        with torch.no_grad():

            logits = model(
                self.dataset()[0]["features"].unsqueeze(0)
            )

        self.assertEqual(
            logits.shape,
            (1, 200, 3),
        )

        self.assertTrue(
            torch.isfinite(logits).all()
        )


if __name__ == "__main__":

    unittest.main()
