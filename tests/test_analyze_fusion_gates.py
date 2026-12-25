import unittest

import numpy as np
import torch

from scripts.analyze_fusion_gates import (
    GateStats,
    gate_components,
)

from src.models.m2_fusion_tcn import build_m2_model
from src.models.fusion_tcn import build_fusion_model


class TestGateAnalysis(unittest.TestCase):

    def test_constant_gate(self):

        stats = GateStats()

        alpha = np.full(
            (10, 128), 0.25, dtype=np.float32
        )

        p = np.ones_like(alpha)
        s = np.ones_like(alpha)

        stats.update(alpha, p, s)

        r = stats.result()

        self.assertEqual(r["valid_frames"], 10)
        self.assertEqual(r["gate_coefficients"], 1280)

        self.assertAlmostEqual(r["gate_mean"], 0.25)
        self.assertAlmostEqual(r["gate_frame_std"], 0.0)
        self.assertAlmostEqual(
            r["acoustic_norm_ratio_mean"], 0.25,
            places=6,
        )

    def test_unequal_branch_magnitude(self):

        stats = GateStats()

        alpha = np.full((2, 128), 0.5)

        p = np.full_like(alpha, 3.0)
        s = np.ones_like(alpha)

        stats.update(alpha, p, s)

        r = stats.result()

        self.assertAlmostEqual(r["gate_mean"], 0.5)
        self.assertAlmostEqual(
            r["acoustic_norm_ratio_mean"], 0.75
        )

    def test_zero_branch_vectors(self):

        stats = GateStats()

        alpha = np.full((3, 128), 0.5)
        zero = np.zeros_like(alpha)

        stats.update(alpha, zero, zero)

        r = stats.result()

        self.assertEqual(r["ratio_valid_frames"], 0)
        self.assertEqual(r["zero_branch_norm_frames"], 3)
        self.assertIsNone(r["acoustic_norm_ratio_mean"])

    def test_saturated_gates(self):

        stats = GateStats()

        alpha = np.zeros((2, 128))
        alpha[1] = 1.0

        p = np.ones_like(alpha)
        s = np.ones_like(alpha)

        stats.update(alpha, p, s)

        r = stats.result()

        self.assertAlmostEqual(
            r["gate_below_005_fraction"], 0.5
        )

        self.assertAlmostEqual(
            r["gate_above_095_fraction"], 0.5
        )

        self.assertAlmostEqual(
            r["gate_frame_std"], 0.5
        )

        self.assertEqual(
            sum(r["histogram_counts"]), 2
        )

    def test_streaming_merge(self):

        a = GateStats()
        b = GateStats()
        reference = GateStats()

        x = np.full((5, 128), 0.2)
        y = np.full((15, 128), 0.8)

        a.update(x, np.ones_like(x), np.ones_like(x))
        b.update(y, np.ones_like(y), np.ones_like(y))

        a.merge(b)

        combined = np.concatenate((x, y))

        reference.update(
            combined,
            np.ones_like(combined),
            np.ones_like(combined),
        )

        self.assertEqual(
            a.result()["valid_frames"], 20
        )

        self.assertAlmostEqual(
            a.result()["gate_mean"],
            reference.result()["gate_mean"],
        )

        self.assertAlmostEqual(
            a.result()["gate_frame_std"],
            reference.result()["gate_frame_std"],
        )

        np.testing.assert_array_equal(
            a.histogram,
            reference.histogram,
        )

    def test_invalid_gate_rejected(self):

        stats = GateStats()

        alpha = np.full((2, 128), 1.1)

        with self.assertRaises(RuntimeError):

            stats.update(
                alpha,
                np.ones_like(alpha),
                np.ones_like(alpha),
            )

    def test_m2c_model_equivalence(self):

        model = build_m2_model("m2c").eval()

        x = torch.randn(2, 20, 592)

        with torch.inference_mode():

            alpha, p, s = gate_components(
                model, x, verify=True
            )

        self.assertEqual(
            tuple(alpha.shape),
            (2, 20, 128),
        )

    def test_m4c_model_equivalence(self):

        model = build_fusion_model("m4c").eval()

        x = torch.randn(2, 20, 640)

        with torch.inference_mode():

            alpha, p, s = gate_components(
                model, x, verify=True
            )

        self.assertEqual(
            tuple(alpha.shape),
            (2, 20, 128),
        )


if __name__ == "__main__":

    unittest.main()
