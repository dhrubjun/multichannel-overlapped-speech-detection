# M2 Acoustic-Spatial Fusion Architectures

## Objective

Investigate whether the effectiveness of acoustic-spatial
fusion depends on the acoustic feature representation.

The M2 models use Log-Mel features rather than pretrained
Pyannote features, while retaining the same PCA-IPD inputs.

## Common features

- Log-Mel: 80 dimensions.
- PCA-IPD: 512 dimensions.
- Total input: 592 dimensions.
- Microphone pairs: 28.
- FFT bins: 64.
- Original Log-Mel normalization preserved.
- PCA whitening disabled.

## Architectures

| Model | Fused dimensions | Parameters |
|---|---:|---:|
| M2-PCA | 592 | 161667 |
| M2-B | 256 | 216195 |
| M2-C | 128 | 240899 |

M2-PCA directly concatenates the original input features.

M2-B independently projects the acoustic and spatial features
to 128 dimensions using linear layers followed by ReLU.
The resulting representations are concatenated.

M2-C uses identical projection branches followed by an
adaptive feature-wise sigmoid gate.

The gate is defined as:

    alpha = sigmoid(W * concat(p, s) + b)

    z = alpha * p + (1 - alpha) * s

Gate weights and biases are initialized to zero, producing
initial gate coefficients of 0.5.

All models use the original SpeechTCN temporal backbone.

## Experimental controls

The projection and gating methods are identical to the
corresponding M4-B and M4-C architectures, except for the
acoustic input dimensionality.

The official dataset split, sequence length, strides,
optimizer, learning rate, batch size, maximum epochs,
early stopping and checkpoint selection remain unchanged.

Random seeds: 42, 43 and 44.

## Reproducibility

The existing M2-PCA dataset and training pipeline are reused.

The trainer supports:

    python -m scripts.train_m2_pca --model m2pca
    python -m scripts.train_m2_pca --model m2b
    python -m scripts.train_m2_pca --model m2c

Smoke and benchmark modes are available for each model.

Existing M2-PCA checkpoint parameter names remain unchanged.

## Research questions

- Does independent projection improve the fusion of Log-Mel
  and PCA-IPD features?
- Does adaptive gating improve overlap detection?
- Does fusion effectiveness depend on the acoustic
  representation?
- Does additional fusion capacity increase overfitting?

Development and test results will be documented after
the corresponding experiments.
