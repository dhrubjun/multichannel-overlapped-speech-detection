import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.all_pairs_dataset import AllPairsDataset


class TestAllPairsDataset(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.meeting = "synthetic_meeting"
        self.n = 250

        m2 = np.zeros(
            (self.n, 592),
            dtype=np.float32,
        )

        m2[:, :80] = 5.0

        # Legacy IPD must not be included in the output.
        m2[:, 80:] = 0.75

        m3 = np.full(
            (self.n, 128),
            9.0,
            dtype=np.float32,
        )

        ipd = np.full(
            (self.n, 3584),
            0.25,
            dtype=np.float32,
        )

        self.labels = (
            np.arange(self.n) % 3
        ).astype(np.int64)

        self.mask = np.ones(
            self.n,
            dtype=bool,
        )

        self.mask[10] = False

        times = (
            np.arange(self.n, dtype=np.float64) + 0.5
        ) * 0.01

        np.save(
            self.root / f"{self.meeting}_m2_592.npy",
            m2,
        )

        np.save(
            self.root / f"{self.meeting}_m3_128.npy",
            m3,
        )

        np.save(
            self.root / f"{self.meeting}_ipd_3584.npy",
            ipd,
        )

        np.savez(
            self.root / f"{self.meeting}_frame_labels.npz",
            labels=self.labels,
            valid_mask=self.mask,
            frame_times=times,
        )

        np.savez(
            self.root / "m1_logmel_train_stats.npz",
            mean=np.ones(80, dtype=np.float32),
            std=np.full(80, 2.0, dtype=np.float32),
        )

        np.savez(
            self.root / "m3_pyannote_train_stats.npz",
            mean=np.ones(128, dtype=np.float32),
            std=np.full(128, 4.0, dtype=np.float32),
        )

    def tearDown(self):

        self.temp.cleanup()

    def make_dataset(self, acoustic, stride=100):

        return AllPairsDataset(
            meetings=[self.meeting],
            stride=stride,
            acoustic=acoustic,
            m2_dir=self.root,
            m3_dir=self.root,
            ipd_dir=self.root,
            label_dir=self.root,
            audit_dir=self.root,
        )

    def test_m2a_shape_and_normalization(self):

        ds = self.make_dataset("logmel")
        sample = ds[0]

        self.assertEqual(len(ds), 3)

        self.assertEqual(
            sample["features"].shape,
            (200, 3664),
        )

        self.assertTrue(
            torch.all(sample["features"][:, :80] == 2.0)
        )

        self.assertTrue(
            torch.all(sample["features"][:, 80:] == 0.25)
        )

    def test_m4a_shape_and_normalization(self):

        ds = self.make_dataset("pyannote")
        sample = ds[0]

        self.assertEqual(
            sample["features"].shape,
            (200, 3712),
        )

        self.assertTrue(
            torch.all(sample["features"][:, :128] == 2.0)
        )

        self.assertTrue(
            torch.all(sample["features"][:, 128:] == 0.25)
        )

    def test_labels_and_mask(self):

        ds = self.make_dataset("logmel")
        sample = ds[0]

        np.testing.assert_array_equal(
            sample["labels"].numpy(),
            self.labels[:200],
        )

        np.testing.assert_array_equal(
            sample["valid_mask"].numpy(),
            self.mask[:200],
        )

        self.assertFalse(sample["valid_mask"][10].item())

    def test_window_stride(self):

        ds = self.make_dataset("logmel", stride=100)

        self.assertEqual(
            [ds[i]["start_frame"] for i in range(len(ds))],
            [0, 100, 200],
        )

        np.testing.assert_array_equal(
            ds[1]["labels"][:150].numpy(),
            self.labels[100:250],
        )

        dev_ds = self.make_dataset("logmel", stride=200)

        self.assertEqual(len(dev_ds), 2)
        self.assertEqual(dev_ds[1]["start_frame"], 200)

    def test_padding(self):

        for acoustic in ("logmel", "pyannote"):

            ds = self.make_dataset(acoustic)
            sample = ds[2]

            self.assertEqual(sample["start_frame"], 200)

            self.assertTrue(
                torch.all(sample["features"][50:] == 0)
            )

            self.assertTrue(
                torch.all(sample["labels"][50:] == -100)
            )

            self.assertFalse(
                sample["valid_mask"][50:].any().item()
            )

            self.assertEqual(
                int(sample["valid_mask"].sum()),
                50,
            )

    def test_memory_mapping_and_dtype(self):

        ds = self.make_dataset("logmel")

        recording = ds.recordings[0]

        self.assertIsInstance(recording[1], np.memmap)
        self.assertIsInstance(recording[2], np.memmap)

        sample = ds[0]

        self.assertEqual(sample["features"].dtype, torch.float32)
        self.assertEqual(sample["labels"].dtype, torch.int64)
        self.assertEqual(sample["valid_mask"].dtype, torch.bool)

    def test_frame_mismatch_rejected(self):

        np.save(
            self.root / f"{self.meeting}_ipd_3584.npy",
            np.zeros((249, 3584), dtype=np.float32),
        )

        with self.assertRaises(ValueError):

            self.make_dataset("logmel")


if __name__ == "__main__":

    unittest.main()

