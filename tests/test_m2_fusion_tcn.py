"""Unit tests for M2 acoustic-spatial fusion models."""

import unittest

import torch

from torch import nn

from src.models.tcn import SpeechTCN

from src.models.m2_fusion_tcn import (
    M2FusionTCN,
    MODEL_NAMES,
    MODEL_SPECS,
    build_m2_model,
    tracked_m2_weights,
)


class TestM2FusionTCN(unittest.TestCase):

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
            2, 200, 592
        )

    def test_all_output_shapes(self):

        for name in MODEL_NAMES:

            with self.subTest(model=name):

                model = build_m2_model(name)

                y = model(self.x)

                self.assertEqual(
                    y.shape,
                    (2, 200, 3),
                )

                self.assertTrue(
                    torch.isfinite(y).all()
                )

    def test_parameter_counts(self):

        for name in MODEL_NAMES:

            with self.subTest(model=name):

                model = build_m2_model(name)

                count = sum(
                    p.numel()
                    for p in model.parameters()
                    if p.requires_grad
                )

                self.assertEqual(
                    count,
                    MODEL_SPECS[name]["parameters"],
                )

    def test_receptive_field(self):

        for name in MODEL_NAMES:

            self.assertEqual(
                build_m2_model(name).receptive_field,
                125,
            )

    def test_original_m2pca_compatibility(self):

        torch.manual_seed(42)

        old = SpeechTCN(
            input_features=592
        ).eval()

        torch.manual_seed(42)

        new = build_m2_model(
            "m2pca"
        ).eval()

        self.assertEqual(
            list(old.state_dict()),
            list(new.state_dict()),
        )

        for name, value in old.state_dict().items():

            torch.testing.assert_close(
                value,
                new.state_dict()[name],
                rtol=0,
                atol=0,
            )

        with torch.no_grad():

            torch.testing.assert_close(
                old(self.x),
                new(self.x),
                rtol=0,
                atol=0,
            )

    def test_m2b_fusion_dimensions(self):

        model = build_m2_model("m2b")

        self.assertEqual(
            model.fuse(self.x).shape,
            (2, 200, 256),
        )

    def test_m2b_concatenation(self):

        model = build_m2_model("m2b")

        p = model.acoustic_projection(
            self.x[..., :80]
        )

        s = model.spatial_projection(
            self.x[..., 80:]
        )

        expected = torch.cat(
            (p, s),
            dim=-1,
        )

        fused, gate = model.fuse(
            self.x,
            return_gate=True,
        )

        self.assertIsNone(gate)

        torch.testing.assert_close(
            fused,
            expected,
        )

    def test_m2c_fusion_dimensions(self):

        model = build_m2_model("m2c")

        fused, alpha = model.fuse(
            self.x,
            return_gate=True,
        )

        self.assertEqual(
            fused.shape,
            (2, 200, 128),
        )

        self.assertEqual(
            alpha.shape,
            (2, 200, 128),
        )

    def test_initial_gate_is_half(self):

        model = build_m2_model("m2c")

        _, alpha = model.fuse(
            self.x,
            return_gate=True,
        )

        torch.testing.assert_close(
            alpha,
            torch.full_like(alpha, 0.5),
        )

    def test_initial_gated_fusion_equation(self):

        model = build_m2_model("m2c")

        p = model.acoustic_projection(
            self.x[..., :80]
        )

        s = model.spatial_projection(
            self.x[..., 80:]
        )

        torch.testing.assert_close(
            model.fuse(self.x),
            0.5 * p + 0.5 * s,
        )

    def test_learned_gate_range(self):

        model = build_m2_model("m2c")

        with torch.no_grad():

            model.gate.weight.normal_(
                mean=0.0,
                std=0.1,
            )

        _, alpha = model.fuse(
            self.x,
            return_gate=True,
        )

        self.assertTrue(
            torch.all(
                (alpha >= 0)
                & (alpha <= 1)
            )
        )

        _, changed_alpha = model.fuse(
            self.x + 1.0,
            return_gate=True,
        )

        self.assertFalse(
            torch.allclose(
                alpha,
                changed_alpha,
            )
        )

    def test_backward_all_models(self):

        labels = torch.randint(
            0, 3, (2, 200)
        )

        for name in MODEL_NAMES:

            with self.subTest(model=name):

                model = build_m2_model(name)

                loss = nn.functional.cross_entropy(
                    model(self.x).reshape(-1, 3),
                    labels.reshape(-1),
                )

                loss.backward()

                for weight in tracked_m2_weights(
                    model
                ).values():

                    self.assertIsNotNone(
                        weight.grad
                    )

                    self.assertTrue(
                        torch.isfinite(
                            weight.grad
                        ).all()
                    )

                    self.assertGreater(
                        float(weight.grad.abs().sum()),
                        0.0,
                    )

    def test_optimizer_updates_all_branches(self):

        for name in ("m2b", "m2c"):

            with self.subTest(model=name):

                model = build_m2_model(name)

                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=0.001,
                )

                weights = tracked_m2_weights(model)

                before = {
                    key: value.detach().clone()
                    for key, value in weights.items()
                }

                optimizer.zero_grad()

                loss = model(self.x).square().mean()

                loss.backward()

                optimizer.step()

                for key, value in weights.items():

                    self.assertFalse(
                        torch.equal(
                            before[key],
                            value.detach(),
                        )
                    )

    def test_checkpoint_roundtrip(self):

        for name in MODEL_NAMES:

            with self.subTest(model=name):

                first = build_m2_model(
                    name
                ).eval()

                second = build_m2_model(
                    name
                ).eval()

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

        model = build_m2_model("m2c")

        with self.assertRaises(ValueError):

            model(torch.randn(2, 200, 640))

        with self.assertRaises(ValueError):

            model(torch.randn(200, 592))

    def test_reject_unknown_model(self):

        with self.assertRaises(ValueError):

            build_m2_model("unknown")

    def test_reject_invalid_projection_dimension(self):

        with self.assertRaises(ValueError):

            M2FusionTCN(
                "m2c",
                projection_dim=0,
            )


if __name__ == "__main__":

    unittest.main()
