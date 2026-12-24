# M2-PCA: Log-Mel and All-Pair PCA-IPD

## Objective

Investigate whether PCA-compressed spatial features from all
28 microphone pairs improve overlap detection when combined
with 80-dimensional Log-Mel features.

## Input features

- Log-Mel dimensions: 80.
- Original IPD dimensions: 3584.
- PCA-IPD dimensions: 512.
- Combined dimensions: 592.
- Microphone pairs: 28.
- FFT bins: 64.
- PCA whitening: disabled.
- PCA explained variance: 61.2520%.

Log-Mel features were copied exactly from the original M2
feature arrays. All 96 meetings passed the migration audit.

Log-Mel features use the original M1 training-only
normalization statistics. PCA-IPD features receive no
additional standardization.

## Architecture

Direct feature concatenation followed by the original SpeechTCN.

- Trainable parameters: 161667.
- Hidden channels: 64.
- Kernel size: 3.
- Dilations: 1, 2, 4, 8, 16.
- Dropout: 0.1.
- Receptive field: 125 frames.
- Frame interval: 10 ms.

The original M2 and M2-PCA have identical architecture and
parameter counts. Their spatial representations differ.

## Training protocol

- Official AMI split: 72 training, 12 development, 12 test.
- Sequence length: 200 frames.
- Training stride: 100 frames.
- Development stride: 200 frames.
- AdamW learning rate: 0.001.
- Weight decay: 0.0001.
- Gradient clipping: 1.0.
- Batch size: 8.
- Maximum epochs: 20.
- Early stopping patience: 5.
- Random seeds: 42, 43, 44.
- Checkpoint selection: development overlap AP.
- Loss: unweighted masked cross-entropy.

## Experimental comparisons

1. M1 versus M2-PCA: contribution of spatial features.
2. M2 versus M2-PCA: four-pair IPD versus all-pair PCA-IPD.
3. M2-PCA versus M4-PCA: Log-Mel versus Pyannote features
   using the same spatial representation.

Increasing microphone-pair coverage and PCA compression are
combined in this experiment and their individual effects
are not isolated.

## Implementation

- scripts/prepare_m2_pca_logmel.py
- scripts/m2_pca_dataset.py
- tests/test_m2_pca_dataset.py
- scripts/train_m2_pca.py

Development and test results will be reported after the
corresponding experiments have been completed.
