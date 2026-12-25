"""Unit tests for PCA acoustic-spatial fusion architectures."""

import unittest

import torch
from torch import nn

from src.models.tcn import SpeechTCN

from src.models.fusion_tcn import (
    FusionTCN,
    build_fusion_model,
    MODEL_NAMES,
)


class TestFusionTCN(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.old_threads = torch.get_num_threads()

        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):

        torch.set_num_threads(cls.old_threads)

    def setUp(self):

        torch.manual_seed(42)

        self.x = torch.randn(
            2, 200, 640
        )

    def model(self, name):

        return build_fusion_model(
            name,
            dropout=0.0,
        )

    def test_all_output_shapes(self):

        for name in MODEL_NAMES:

            with self.subTest(model=name):

                model = self.model(name)

                y = model(self.x)

                self.assertEqual(
                    y.shape,
                    (2, 200, 3),
                )

                self.assertTrue(
                    torch.isfinite(y).all()
                )

    def test_fusion_dimensions(self):

        expected = {
            "m4pca": 640,
            "m4b": 256,
            "m4c": 128,
        }

        for name, dimensions in expected.items():

            with self.subTest(model=name):

                model = self.model(name)

                self.assertEqual(
                    model.fuse(self.x).shape,
                    (2, 200, dimensions),
                )

    def test_direct_concatenation_unchanged(self):

        model = self.model("m4pca")

        torch.testing.assert_close(
            model.fuse(self.x),
            self.x,
            rtol=0,
            atol=0,
        )

    def test_direct_model_matches_original_tcn(self):

        model = self.model("m4pca")

        original = SpeechTCN(
            input_features=640,
            dropout=0.0,
        )

        original.load_state_dict(
            model.backbone.state_dict()
        )

        model.eval()
        original.eval()

        with torch.no_grad():

            torch.testing.assert_close(
                model(self.x),
                original(self.x),
                rtol=0,
                atol=0,
            )

    def test_projection_concatenation(self):

        model = self.model("m4b")

        p = model.acoustic_projection(
            self.x[..., :128]
        )

        s = model.spatial_projection(
            self.x[..., 128:]
        )

        expected = torch.cat(
            (p, s),
            dim=-1,
        )

        torch.testing.assert_close(
            model.fuse(self.x),
            expected,
        )

    def test_initial_gate_is_half(self):

        model = self.model("m4c")

        _, alpha = model.fuse(
            self.x,
            return_gate=True,
        )

        self.assertEqual(
            alpha.shape,
            (2, 200, 128),
        )

        torch.testing.assert_close(
            alpha,
            torch.full_like(alpha, 0.5),
        )

    def test_gate_range(self):

        model = self.model("m4c")

        with torch.no_grad():

            model.gate.weight.normal_()
            model.gate.bias.normal_()

        _, alpha = model.fuse(
            self.x,
            return_gate=True,
        )

        self.assertTrue(
            torch.all(alpha >= 0)
        )

        self.assertTrue(
            torch.all(alpha <= 1)
        )

    def test_weighted_fusion_formula(self):

        model = self.model("m4c")

        fused, alpha = model.fuse(
            self.x,
            return_gate=True,
        )

        p = model.acoustic_projection(
            self.x[..., :128]
        )

        s = model.spatial_projection(
            self.x[..., 128:]
        )

        expected = (
            alpha * p
            + (1.0 - alpha) * s
        )

        torch.testing.assert_close(
            fused,
            expected,
        )

    def test_gate_prefers_acoustic(self):

        model = self.model("m4c")

        with torch.no_grad():

            model.gate.weight.zero_()
            model.gate.bias.fill_(20.0)

        fused = model.fuse(self.x)

        expected = model.acoustic_projection(
            self.x[..., :128]
        )

        torch.testing.assert_close(
            fused,
            expected,
            atol=1e-6,
            rtol=1e-6,
        )

    def test_gate_prefers_spatial(self):

        model = self.model("m4c")

        with torch.no_grad():

            model.gate.weight.zero_()
            model.gate.bias.fill_(-20.0)

        fused = model.fuse(self.x)

        expected = model.spatial_projection(
            self.x[..., 128:]
        )

        torch.testing.assert_close(
            fused,
            expected,
            atol=1e-6,
            rtol=1e-6,
        )

    def test_gate_changes_with_input(self):

        model = self.model("m4c")

        with torch.no_grad():

            model.gate.weight.normal_(
                mean=0.0,
                std=0.1,
            )

        _, first = model.fuse(
            self.x,
            return_gate=True,
        )

        _, second = model.fuse(
            self.x + 1.0,
            return_gate=True,
        )

        self.assertFalse(
            torch.allclose(first, second)
        )

    def test_backward_all_models(self):

        labels = torch.randint(
            0, 3, (2, 200)
        )

        for name in MODEL_NAMES:

            with self.subTest(model=name):

                model = self.model(name)

                logits = model(self.x)

                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, 3),
                    labels.reshape(-1),
                )

                loss.backward()

                for param in model.parameters():

                    if param.requires_grad:

                        self.assertIsNotNone(
                            param.grad
                        )

                        self.assertTrue(
                            torch.isfinite(
                                param.grad
                            ).all()
                        )

    def test_both_projection_branches_receive_gradients(self):

        for name in ("m4b", "m4c"):

            with self.subTest(model=name):

                model = self.model(name)

                loss = model(self.x).square().mean()

                loss.backward()

                for branch in (
                    model.acoustic_projection,
                    model.spatial_projection,
                ):

                    grad = branch[0].weight.grad

                    self.assertIsNotNone(grad)

                    self.assertGreater(
                        float(grad.abs().sum()),
                        0.0,
                    )

    def test_gate_receives_gradient(self):

        model = self.model("m4c")

        loss = model(self.x).square().mean()

        loss.backward()

        self.assertIsNotNone(
            model.gate.weight.grad
        )

        self.assertGreater(
            float(
                model.gate.weight.grad.abs().sum()
            ),
            0.0,
        )

    def test_optimizer_updates_gate(self):

        model = self.model("m4c")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.001,
        )

        before = (
            model.gate.weight.detach().clone()
        )

        optimizer.zero_grad()

        loss = model(self.x).square().mean()

        loss.backward()
        optimizer.step()

        self.assertFalse(
            torch.equal(
                before,
                model.gate.weight.detach(),
            )
        )

    def test_receptive_field(self):

        for name in MODEL_NAMES:

            with self.subTest(model=name):

                self.assertEqual(
                    self.model(name).receptive_field,
                    125,
                )

    def test_parameter_counts(self):

        expected = {
            "m4pca": 164739,
            "m4b": 222339,
            "m4c": 247043,
        }

        for name, count in expected.items():

            with self.subTest(model=name):

                self.assertEqual(
                    self.model(name).trainable_parameters,
                    count,
                )

    def test_checkpoint_roundtrip(self):

        for name in MODEL_NAMES:

            with self.subTest(model=name):

                first = self.model(name).eval()
                second = self.model(name).eval()

                second.load_state_dict(
                    first.state_dict(),
                    strict=True,
                )

                with torch.no_grad():

                    torch.testing.assert_close(
                        first(self.x),
                        second(self.x),
                        rtol=0,
                        atol=0,
                    )

    def test_reject_invalid_input(self):

        model = self.model("m4c")

        with self.assertRaises(ValueError):

            model(torch.randn(2, 200, 639))

        with self.assertRaises(ValueError):

            model(torch.randn(200, 640))

    def test_reject_unknown_model(self):

        with self.assertRaises(ValueError):

            FusionTCN("unknown")

    def test_reject_invalid_projection_dimension(self):

        with self.assertRaises(ValueError):

            FusionTCN(
                "m4c",
                projection_dim=0,
            )


if __name__ == "__main__":

    unittest.main()
