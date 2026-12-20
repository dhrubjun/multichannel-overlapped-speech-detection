"""Synthetic tests for training-only IPD PCA fitting."""

import csv
import tempfile
import unittest

from pathlib import Path

import numpy as np

from scripts.fit_ipd_pca import (
    allocate_samples,
    load_valid_indices,
    sample_frame_indices,
    read_selected_rows,
    read_training_audit,
    fit_pca,
    project_ipd,
    reserve_output,
    save_npz_atomic,
)


class TestIPDPCA(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):

        self.temp.cleanup()

    def test_proportional_allocation(self):

        quotas = allocate_samples(
            [100, 200, 300],
            60,
        )

        np.testing.assert_array_equal(
            quotas,
            [10, 20, 30],
        )

        self.assertEqual(int(quotas.sum()), 60)

    def test_largest_remainder_rounding(self):

        quotas = allocate_samples(
            [100, 200, 300],
            61,
        )

        np.testing.assert_array_equal(
            quotas,
            [10, 20, 31],
        )

    def test_invalid_sample_count_rejected(self):

        with self.assertRaises(ValueError):

            allocate_samples(
                [100, 200],
                301,
            )

    def test_all_meetings_represented(self):

        with self.assertRaises(ValueError):

            allocate_samples(
                [100, 200, 300],
                1,
            )

    def test_training_partition_only(self):

        path = self.root / "audit.csv"

        splits = {
            "train": ["train_a", "train_b"],
            "development": ["dev_a"],
            "test": ["test_a"],
        }

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "split",
                "meeting",
                "frames",
                "valid_frames",
                "status",
            ])

            writer.writerows([
                ["train", "train_a", 100, 90, "PASS"],
                ["train", "train_b", 200, 180, "PASS"],
                ["development", "dev_a", 50, 45, "PASS"],
                ["test", "test_a", 80, 75, "PASS"],
            ])

        rows = read_training_audit(
            splits,
            path,
            expected_valid=270,
        )

        self.assertEqual(
            [row["meeting"] for row in rows],
            ["train_a", "train_b"],
        )

        self.assertEqual(
            sum(row["valid_frames"] for row in rows),
            270,
        )

        with self.assertRaises(ValueError):

            read_training_audit(
                splits,
                path,
                expected_valid=999,
            )

    def test_valid_frame_selection(self):

        path = self.root / "labels.npz"

        mask = np.array([
            True, False, True, False,
            True, True, False, True,
        ])

        labels = np.arange(8) % 3
        times = (np.arange(8) + 0.5) * 0.01

        np.savez(
            path,
            labels=labels,
            valid_mask=mask,
            frame_times=times,
        )

        valid = load_valid_indices(
            path,
            expected_frames=8,
            expected_valid=5,
        )

        np.testing.assert_array_equal(
            valid,
            [0, 2, 4, 5, 7],
        )

        with self.assertRaises(ValueError):

            load_valid_indices(path, 8, 6)

    def test_reproducible_sampling(self):

        valid = np.arange(0, 1000, 2)

        selected_a = sample_frame_indices(
            valid,
            100,
            np.random.default_rng(42),
        )

        selected_b = sample_frame_indices(
            valid,
            100,
            np.random.default_rng(42),
        )

        np.testing.assert_array_equal(
            selected_a,
            selected_b,
        )

        self.assertEqual(len(selected_a), 100)

        self.assertTrue(
            np.isin(selected_a, valid).all()
        )

        self.assertTrue(
            np.all(np.diff(selected_a) > 0)
        )

    def test_memory_mapped_row_reads(self):

        rng = np.random.default_rng(42)

        x = rng.uniform(
            -1, 1, size=(100, 12)
        ).astype(np.float32)

        path = self.root / "ipd.npy"

        np.save(path, x)

        indices = np.array([0, 4, 10, 30, 99])

        output = np.empty(
            (len(indices), 12),
            dtype=np.float32,
        )

        read_selected_rows(
            path,
            indices,
            output,
            expected_frames=100,
            input_dim=12,
            chunk_frames=2,
        )

        np.testing.assert_array_equal(
            output,
            x[indices],
        )

    def test_nonfinite_ipd_rejected(self):

        x = np.zeros(
            (20, 12),
            dtype=np.float32,
        )

        x[5, 0] = np.nan

        path = self.root / "invalid.npy"

        np.save(path, x)

        output = np.empty(
            (1, 12),
            dtype=np.float32,
        )

        with self.assertRaises(ValueError):

            read_selected_rows(
                path,
                np.array([5]),
                output,
                expected_frames=20,
                input_dim=12,
            )

    def test_pca_and_portable_projection(self):

        rng = np.random.default_rng(42)

        samples = rng.uniform(
            -1, 1, size=(256, 24)
        ).astype(np.float32)

        arrays, validation = fit_pca(
            samples,
            n_components=6,
            seed=42,
            threads=1,
        )

        self.assertEqual(
            arrays["mean"].shape,
            (24,),
        )

        self.assertEqual(
            arrays["components"].shape,
            (6, 24),
        )

        self.assertEqual(
            arrays["components"].dtype,
            np.float32,
        )

        projected = project_ipd(
            samples,
            arrays["mean"],
            arrays["components"],
        )

        self.assertEqual(
            projected.shape,
            (256, 6),
        )

        self.assertTrue(
            np.isfinite(projected).all()
        )

        self.assertTrue(
            validation["projection_equivalence_passed"]
        )

        self.assertLessEqual(
            validation["max_orthogonality_error"],
            2e-4,
        )

        self.assertLessEqual(
            float(arrays["explained_variance_ratio"].sum()),
            1.00001,
        )

    def test_parameter_save_and_reload(self):

        path = self.root / "parameters.npz"

        components = np.ones(
            (6, 24),
            dtype=np.float32,
        )

        mean = np.zeros(
            24,
            dtype=np.float32,
        )

        save_npz_atomic(
            path,
            components=components,
            mean=mean,
        )

        with np.load(path, allow_pickle=False) as data:

            np.testing.assert_array_equal(
                data["components"],
                components,
            )

            np.testing.assert_array_equal(
                data["mean"],
                mean,
            )

        self.assertFalse(
            path.with_suffix(".npz.tmp").exists()
        )

    def test_output_overwrite_protection(self):

        output = self.root / "pca_run"

        reserve_output(output)

        marker = output / "existing_result.txt"
        marker.write_text("Preserve me")

        with self.assertRaises(FileExistsError):

            reserve_output(output)

        self.assertEqual(
            marker.read_text(),
            "Preserve me",
        )


if __name__ == "__main__":
    unittest.main()
