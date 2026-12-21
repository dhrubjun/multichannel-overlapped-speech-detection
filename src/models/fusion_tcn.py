"""Acoustic-spatial fusion architectures using the existing SpeechTCN."""

import torch
from torch import nn

from src.models.tcn import SpeechTCN


ACOUSTIC_DIM = 128
SPATIAL_DIM = 512
INPUT_DIM = ACOUSTIC_DIM + SPATIAL_DIM

MODEL_NAMES = (
    "m4pca",
    "m4b",
    "m4c",
)


class FusionTCN(nn.Module):

    """
    M4-PCA: direct concatenation.
    M4-B: independent projections and concatenation.
    M4-C: independent projections and adaptive gated fusion.

    Input:  (batch, time, 640)
    Output: (batch, time, 3)
    """

    def __init__(
        self,
        model_name="m4pca",
        projection_dim=128,
        hidden_channels=64,
        num_classes=3,
        kernel_size=3,
        dilations=(1, 2, 4, 8, 16),
        dropout=0.1,
    ):

        super().__init__()

        if model_name not in MODEL_NAMES:

            raise ValueError(
                f"Unknown fusion model: {model_name}"
            )

        if (
            not isinstance(projection_dim, int)
            or projection_dim < 1
        ):

            raise ValueError(
                "Projection dimension must be positive"
            )

        self.model_name = model_name
        self.projection_dim = projection_dim
        self.input_features = INPUT_DIM

        self.acoustic_projection = None
        self.spatial_projection = None
        self.gate = None

        if model_name == "m4pca":

            fused_dim = INPUT_DIM

        else:

            self.acoustic_projection = nn.Sequential(
                nn.Linear(
                    ACOUSTIC_DIM,
                    projection_dim,
                ),
                nn.ReLU(),
            )

            self.spatial_projection = nn.Sequential(
                nn.Linear(
                    SPATIAL_DIM,
                    projection_dim,
                ),
                nn.ReLU(),
            )

            if model_name == "m4b":

                fused_dim = 2 * projection_dim

            else:

                self.gate = nn.Linear(
                    2 * projection_dim,
                    projection_dim,
                )

                # Begin with equal modality weights.
                nn.init.zeros_(self.gate.weight)
                nn.init.zeros_(self.gate.bias)

                fused_dim = projection_dim

        self.fused_dim = fused_dim

        self.backbone = SpeechTCN(
            input_features=fused_dim,
            hidden_channels=hidden_channels,
            num_classes=num_classes,
            kernel_size=kernel_size,
            dilations=dilations,
            dropout=dropout,
        )

    def fuse(self, x, return_gate=False):

        if x.ndim != 3 or x.shape[-1] != INPUT_DIM:

            raise ValueError(
                "Expected input shape (batch, time, 640)"
            )

        if self.model_name == "m4pca":

            if return_gate:
                return x, None

            return x

        acoustic = x[..., :ACOUSTIC_DIM]
        spatial = x[..., ACOUSTIC_DIM:]

        p = self.acoustic_projection(acoustic)
        s = self.spatial_projection(spatial)

        combined = torch.cat((p, s), dim=-1)

        if self.model_name == "m4b":

            if return_gate:
                return combined, None

            return combined

        alpha = torch.sigmoid(
            self.gate(combined)
        )

        fused = alpha * p + (1.0 - alpha) * s

        if return_gate:
            return fused, alpha

        return fused

    def forward(self, x):

        fused = self.fuse(x)

        return self.backbone(fused)

    @property
    def receptive_field(self):

        return self.backbone.receptive_field

    @property
    def trainable_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )


def build_fusion_model(model_name, **kwargs):

    return FusionTCN(
        model_name=model_name,
        **kwargs,
    )
