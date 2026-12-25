"""Log-Mel and PCA-IPD fusion architectures."""

import torch

from torch import nn

from src.models.tcn import SpeechTCN


ACOUSTIC_DIM = 80
SPATIAL_DIM = 512
INPUT_DIM = ACOUSTIC_DIM + SPATIAL_DIM

MODEL_NAMES = (
    "m2pca",
    "m2b",
    "m2c",
)

MODEL_SPECS = {
    "m2pca": {
        "name": "M2-PCA",
        "directory": "m2pca_592",
        "parameters": 161667,
        "fused_dim": 592,
    },
    "m2b": {
        "name": "M2-B",
        "directory": "m2b_projection_256",
        "parameters": 216195,
        "fused_dim": 256,
    },
    "m2c": {
        "name": "M2-C",
        "directory": "m2c_gated_128",
        "parameters": 240899,
        "fused_dim": 128,
    },
}


class M2FusionTCN(nn.Module):

    """
    M2-B: independent projections and concatenation.

    M2-C: independent projections and adaptive gated fusion.

    Input:  (batch, time, 592)
    Output: (batch, time, 3)
    """

    def __init__(
        self,
        model_name,
        projection_dim=128,
        hidden_channels=64,
        num_classes=3,
        kernel_size=3,
        dilations=(1, 2, 4, 8, 16),
        dropout=0.1,
    ):

        super().__init__()

        if model_name not in ("m2b", "m2c"):

            raise ValueError(
                f"Unknown fusion architecture: {model_name}"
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

        if model_name == "m2b":

            self.gate = None

            self.fused_dim = 2 * projection_dim

        else:

            self.gate = nn.Linear(
                2 * projection_dim,
                projection_dim,
            )

            # Match the M4-C gate initialization.
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

            self.fused_dim = projection_dim

        self.backbone = SpeechTCN(
            input_features=self.fused_dim,
            hidden_channels=hidden_channels,
            num_classes=num_classes,
            kernel_size=kernel_size,
            dilations=dilations,
            dropout=dropout,
        )

    def fuse(self, x, return_gate=False):

        if x.ndim != 3 or x.shape[-1] != INPUT_DIM:

            raise ValueError(
                "Expected input shape (batch, time, 592)"
            )

        acoustic = x[..., :ACOUSTIC_DIM]

        spatial = x[..., ACOUSTIC_DIM:]

        p = self.acoustic_projection(acoustic)

        s = self.spatial_projection(spatial)

        combined = torch.cat(
            (p, s),
            dim=-1,
        )

        if self.model_name == "m2b":

            if return_gate:

                return combined, None

            return combined

        alpha = torch.sigmoid(
            self.gate(combined)
        )

        fused = (
            alpha * p
            + (1.0 - alpha) * s
        )

        if return_gate:

            return fused, alpha

        return fused

    def forward(self, x):

        return self.backbone(
            self.fuse(x)
        )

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


def build_m2_model(model_name="m2pca", **kwargs):

    if model_name == "m2pca":

        # Preserve the original M2-PCA model and checkpoint
        # parameter names exactly.
        return SpeechTCN(
            input_features=INPUT_DIM,
            **kwargs,
        )

    if model_name in ("m2b", "m2c"):

        return M2FusionTCN(
            model_name=model_name,
            **kwargs,
        )

    raise ValueError(
        f"Unknown M2 model: {model_name}"
    )


def tracked_m2_weights(model):

    """Return weights checked during real-data smoke tests."""

    if isinstance(model, SpeechTCN):

        return {
            "backbone": model.input_projection.weight,
        }

    weights = {
        "backbone": (
            model.backbone.input_projection.weight
        ),
        "acoustic_projection": (
            model.acoustic_projection[0].weight
        ),
        "spatial_projection": (
            model.spatial_projection[0].weight
        ),
    }

    if model.gate is not None:

        weights["gate"] = model.gate.weight

    return weights
