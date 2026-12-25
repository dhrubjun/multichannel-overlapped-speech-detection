"""Unit tests for chunked IPD PCA transformation."""

import csv
import json
import tempfile
import unittest

from pathlib import Path

import numpy as np

from scripts.transform_ipd_pca import (
    transform_array,
    validate_transformed_array,
    process_meeting,
    read_alignment_audit,
    publish_file,
    sha256_file,
)


class TestTransformIPDPCA(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.input_path = self.root / "input.npy"
        self.output_path = self.root / "output.npy"
        self.output_dir = self.root / "compressed"

        rng = np.random.default_rng(42)

        self.x = rng.uniform(
            -1, 1, size=(23, 8)
        ).astype(np.float32)

        self.mean = np.linspace(
            -0.2, 0.2, 8,
            dtype=np.float32,
        )

        self.components = np.eye(
            8, dtype=np.float32
        )[:3]

        np.save(self.input_path, self.x)

        self.row = {
            "meeting": "TEST001",
            "split": "train",
            "frames": 23,
            "valid_frames": 20,
        }

        self.signature = {
            "input_file_bytes":
                self.input_path.stat().st_size,
            "input_file_mtime_ns":
                self.input_path.stat().st_mtime_ns,
            "label_sha256": "synthetic-label-hash",
            "metadata_sha256": "synthetic-metadata-hash",
        }

        self.pca_hash = "a" * 64

    def tearDown(self):

        self.temp.cleanup()

    def transform(self, chunk_frames=5):

        transform_array(
            self.input_path,
            self.output_path,
            len(self.x),
            self.mean,
            self.components,
            chunk_frames,
        )

    def process(self, pca_hash=None):

        return process_meeting(
            self.row,
            self.input_path,
            self.output_dir,
            self.mean,
            self.components,
            pca_hash or self.pca_hash,
            self.signature,
            chunk_frames=5,
        )

    def test_projection_correctness(self):

        self.transform()

        actual = np.load(self.output_path)

        expected = (
            self.x - self.mean
        ) @ self.components.T

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_shape_and_dtype(self):

        self.transform()

        actual = np.load(self.output_path)

        self.assertEqual(actual.shape, (23, 3))
        self.assertEqual(actual.dtype, np.float32)

    def test_chunk_boundary_and_last_frame(self):

        self.transform(chunk_frames=7)

        actual = np.load(self.output_path)

        expected = (
            self.x - self.mean
        ) @ self.components.T

        for index in (0, 6, 7, 13, 14, 20, 21, 22):

            np.testing.assert_allclose(
                actual[index],
                expected[index],
                atol=1e-6,
            )

    def test_chunk_larger_than_meeting(self):

        self.transform(chunk_frames=100)

        actual = np.load(self.output_path)

        self.assertEqual(actual.shape, (23, 3))

    def test_reject_nonfinite_input(self):

        self.x[9, 2] = np.nan

        np.save(self.input_path, self.x)

        with self.assertRaises(ValueError):

            self.transform()

    def test_reject_out_of_range_ipd(self):

        self.x[9, 2] = 2.0

        np.save(self.input_path, self.x)

        with self.assertRaises(ValueError):

            self.transform()

    def test_reject_wrong_input_shape(self):

        np.save(
            self.input_path,
            self.x[:-1],
        )

        with self.assertRaises(ValueError):

            self.transform()

    def test_reject_wrong_dtype(self):

        np.save(
            self.input_path,
            self.x.astype(np.float64),
        )

        with self.assertRaises(ValueError):

            self.transform()

    def test_refuse_overwrite(self):

        self.transform()

        original_hash = sha256_file(self.output_path)

        with self.assertRaises(ValueError):

            self.transform()

        self.assertEqual(
            original_hash,
            sha256_file(self.output_path),
        )

    def test_output_projection_validation(self):

        self.transform()

        error = validate_transformed_array(
            self.input_path,
            self.output_path,
            len(self.x),
            self.mean,
            self.components,
            chunk_frames=5,
        )

        self.assertLessEqual(error, 2e-5)

    def test_reject_corrupted_projection(self):

        self.transform()

        y = np.load(self.output_path)

        y[0, 0] += 1.0

        np.save(self.output_path, y)

        with self.assertRaises(AssertionError):

            validate_transformed_array(
                self.input_path,
                self.output_path,
                len(self.x),
                self.mean,
                self.components,
                chunk_frames=5,
            )

    def test_reject_nonfinite_output(self):

        self.transform()

        y = np.load(self.output_path)

        y[10, 0] = np.inf

        np.save(self.output_path, y)

        with self.assertRaises(ValueError):

            validate_transformed_array(
                self.input_path,
                self.output_path,
                len(self.x),
                self.mean,
                self.components,
                chunk_frames=5,
            )

    def test_completed_meeting_restart(self):

        first = self.process()

        self.assertEqual(
            first["status"],
            "transformed",
        )

        path = (
            self.output_dir
            / "TEST001_ipd_pca_3.npy"
        )

        before = path.stat().st_mtime_ns

        second = self.process()

        self.assertEqual(
            second["status"],
            "validated_existing",
        )

        self.assertEqual(
            first["output_sha256"],
            second["output_sha256"],
        )

        self.assertEqual(
            before,
            path.stat().st_mtime_ns,
        )

    def test_interrupted_meeting_restart(self):

        staging = (
            self.output_dir
            / ".TEST001_ipd_pca_3.work"
        )

        staging.mkdir(parents=True)

        (staging / "TEST001_ipd_pca_3.npy").write_bytes(
            b"incomplete array"
        )

        result = self.process()

        self.assertEqual(
            result["status"],
            "transformed",
        )

        self.assertFalse(staging.exists())

    def test_interrupted_publication_recovery(self):

        self.process()

        final_array = (
            self.output_dir
            / "TEST001_ipd_pca_3.npy"
        )

        final_metadata = (
            self.output_dir
            / "TEST001_ipd_pca_3.json"
        )

        staging = (
            self.output_dir
            / ".TEST001_ipd_pca_3.work"
        )

        staging.mkdir()

        staged_array = staging / final_array.name
        staged_metadata = staging / final_metadata.name

        staged_array.hardlink_to(final_array)

        final_metadata.rename(staged_metadata)

        result = self.process()

        self.assertEqual(
            result["status"],
            "validated_existing",
        )

        self.assertTrue(final_metadata.exists())
        self.assertFalse(staging.exists())

    def test_reject_changed_pca_hash(self):

        self.process()

        with self.assertRaises(ValueError):

            self.process(pca_hash="b" * 64)

    def test_reject_changed_source_signature(self):

        self.process()

        self.signature["label_sha256"] = "changed"

        with self.assertRaises(ValueError):

            self.process()

    def test_reject_corrupted_existing_output(self):

        self.process()

        path = (
            self.output_dir
            / "TEST001_ipd_pca_3.npy"
        )

        y = np.load(path)

        y[1, 1] += 0.5

        np.save(path, y)

        with self.assertRaises(ValueError):

            self.process()

    def test_reject_unowned_final_array(self):

        self.output_dir.mkdir()

        path = (
            self.output_dir
            / "TEST001_ipd_pca_3.npy"
        )

        np.save(
            path,
            np.zeros((23, 3), dtype=np.float32),
        )

        original_hash = sha256_file(path)

        with self.assertRaises(ValueError):

            self.process()

        self.assertEqual(
            original_hash,
            sha256_file(path),
        )

    def test_publication_refuses_overwrite(self):

        source = self.root / "source.txt"
        destination = self.root / "destination.txt"

        source.write_text("new")
        destination.write_text("existing")

        with self.assertRaises(ValueError):

            publish_file(source, destination)

        self.assertEqual(
            destination.read_text(),
            "existing",
        )

    def test_alignment_audit_validation(self):

        audit = self.root / "audit.csv"

        fields = [
            "split",
            "meeting",
            "frames",
            "valid_frames",
            "status",
        ]

        with audit.open("w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fields,
            )

            writer.writeheader()

            writer.writerow({
                **self.row,
                "status": "PASS",
            })

        rows = read_alignment_audit(
            {"train": ["TEST001"]},
            audit,
            expected_valid={"train": 20},
        )

        self.assertEqual(rows, [self.row])

        with self.assertRaises(ValueError):

            read_alignment_audit(
                {"train": ["TEST001"]},
                audit,
                expected_valid={"train": 21},
            )


if __name__ == "__main__":

    unittest.main()
