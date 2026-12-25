import unittest

import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader

from scripts.evaluate_pca_fusion import (
    evaluate_loader,
    metrics_from_predictions,
    verify_development,
)

from src.training.evaluation import evaluate_model


class TestFusionEvaluation(unittest.TestCase):

    def setUp(self):

        # Treat synthetic features directly as logits.
        self.model = nn.Identity()

        self.samples = [
            {
                "features": torch.tensor([
                    [3.0, 0.0, 0.0],
                    [0.0, 3.0, 0.0],
                    [0.0, 0.0, 3.0],
                    [0.0, 2.0, 1.0],
                    [0.0, 0.0, 5.0],
                ]),
                "labels": torch.tensor([
                    0, 1, 2, 2, -100
                ]),
                "valid_mask": torch.tensor([
                    True, True, True, True, False
                ]),
            },
            {
                "features": torch.tensor([
                    [0.0, 0.0, 3.0],
                    [0.0, 2.0, 1.0],
                    [0.0, 0.0, 3.0],
                    [3.0, 0.0, 0.0],
                    [0.0, 0.0, 5.0],
                ]),
                "labels": torch.tensor([
                    2, 1, 1, 0, 2
                ]),
                "valid_mask": torch.tensor([
                    True, True, True, True, False
                ]),
            },
        ]

        self.loader = DataLoader(
            self.samples,
            batch_size=1,
            shuffle=False,
        )

    def evaluate_new(self):

        cm, scores, labels, loss_sum = (
            evaluate_loader(
                self.model,
                self.loader,
            )
        )

        return metrics_from_predictions(
            cm,
            scores,
            labels,
            loss_sum,
        )

    def test_metric_parity(self):

        original = evaluate_model(
            self.model,
            self.loader,
            device="cpu",
        )

        new = self.evaluate_new()

        for metric in (
            "overlap_ap",
            "overlap_precision",
            "overlap_recall",
            "overlap_f1",
            "macro_f1",
            "loss",
        ):

            self.assertAlmostEqual(
                original[metric],
                new[metric],
                places=7,
            )

    def test_confusion_matrix_parity(self):

        original = evaluate_model(
            self.model,
            self.loader,
        )

        new = self.evaluate_new()

        np.testing.assert_array_equal(
            original["confusion_matrix"],
            new["confusion_matrix"],
        )

    def test_invalid_frame_exclusion(self):

        new = self.evaluate_new()

        self.assertEqual(
            new["valid_frames"],
            8,
        )

    def test_expected_confusion_matrix(self):

        new = self.evaluate_new()

        np.testing.assert_array_equal(
            new["confusion_matrix"],
            [
                [2, 0, 0],
                [0, 2, 1],
                [0, 1, 2],
            ],
        )

    def test_development_verification(self):

        result = self.evaluate_new()

        checkpoint = {
            "dev_metrics": result.copy()
        }

        errors = verify_development(
            result,
            checkpoint,
        )

        self.assertTrue(
            all(x == 0 for x in errors.values())
        )

    def test_development_mismatch_rejected(self):

        result = self.evaluate_new()

        checkpoint = {
            "dev_metrics": result.copy()
        }

        checkpoint["dev_metrics"][
            "overlap_ap"
        ] += 0.01

        with self.assertRaises(RuntimeError):

            verify_development(
                result,
                checkpoint,
            )


if __name__ == "__main__":

    unittest.main()
