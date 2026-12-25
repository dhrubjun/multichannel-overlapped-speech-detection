# PCA Acoustic-Spatial Fusion Architectures

## Objective

Investigate whether improved acoustic-spatial feature fusion
enhances overlapped speech detection using pretrained Pyannote
features and all-pair spatial IPD features.

## Input features

- Pyannote intermediate features: 128 dimensions.
- All-pair IPD: 28 microphone pairs and 64 frequency bins.
- Original IPD dimensions: 3584.
- PCA-compressed IPD dimensions: 512.
- Combined input dimensions: 640.
- PCA fitting: 100000 valid training frames.
- PCA random seed: 42.
- PCA whitening: disabled.
- Cumulative explained variance: 61.2520%.

## Dataset protocol

The original official AMI ES/IS split is preserved:

- Training: 72 meetings.
- Development: 12 meetings.
- Test: 12 meetings.

Each sequence contains 200 frames with a 10 ms frame interval.

Training uses a stride of 100 frames. Development and test
use a stride of 200 frames.

Pyannote features use the original training-only normalization
statistics. PCA-IPD features are not additionally standardized.

Original labels, validity masks and frame ordering are preserved.
Padded feature values are zero, padded labels are -100, and
padded validity masks are false.

## M4-PCA

Direct concatenation of 128-dimensional Pyannote features and
512-dimensional PCA-IPD features.

The combined 640-dimensional representation is processed by the
original SpeechTCN architecture.

Trainable parameters: 164739.

## M4-B

Independent acoustic and spatial projections:

- Pyannote: Linear(128, 128) followed by ReLU.
- PCA-IPD: Linear(512, 128) followed by ReLU.

The projected features are concatenated into a 256-dimensional
representation before SpeechTCN.

Trainable parameters: 222339.

## M4-C

Independent acoustic and spatial projections as in M4-B.

A feature-wise sigmoid gate maps the concatenated 256-dimensional
representation to 128 gate coefficients.

The fused representation is:

    Z = alpha * P + (1 - alpha) * S

The gate is initialized with zero weights and biases, producing
an initial coefficient of 0.5.

The resulting 128-dimensional representation is processed by
SpeechTCN.

Trainable parameters: 247043.

## Common temporal backbone

- Hidden channels: 64.
- Kernel size: 3.
- Dilations: 1, 2, 4, 8, 16.
- Dropout: 0.1.
- Receptive field: 125 frames.
- Output classes: no speech, single speaker, overlapping speech.

## Experimental controls

M4-PCA retains the original M4 parameter count and provides
a comparison of the spatial feature representations.

M4-B and M4-C introduce additional trainable parameters.
Differences in model capacity must be considered when interpreting
performance improvements.

The projection dimension and gate architecture are design choices,
not experimentally established optimal configurations.

Model selection will use development-set overlap average precision.
The previously evaluated test partition is retained for consistent
follow-up comparison and is not an untouched external test set.

## Implementation files

- scripts/pca_fusion_dataset.py
- src/models/fusion_tcn.py
- tests/test_pca_fusion_dataset.py
- tests/test_fusion_tcn.py

## Validation

Validation is required before full training:

- Dataset unit tests.
- Fusion architecture unit tests.
- Official partition and frame-count checks.
- Real-data batch validation.
- Forward and backward passes.
- Gradient and optimizer-update checks.

Classification performance and full training runtime will be
reported after the corresponding experiments have been completed.
