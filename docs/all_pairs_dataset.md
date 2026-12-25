# Common All-Pair IPD Dataset Loader

## 1. Objective

Implement a common memory-mapped dataset loader for the
extended multichannel overlapped speech detection experiments.

The implementation supports M2-A and M4-A while preserving
the existing dataset splits, normalization, windowing policy
and frame-level classification labels.

## 2. Model configurations

| Model | Acoustic features | IPD features | Total |
|---|---:|---:|---:|
| M2 | 80 | 512 | 592 |
| M2-A | 80 | 3584 | 3664 |
| M4 | 128 | 512 | 640 |
| M4-A | 128 | 3584 | 3712 |

M2-A uses Log-Mel acoustic features.

M4-A uses pretrained Pyannote intermediate features.

Both extended configurations use all 28 microphone pairs
with 64 selected FFT bins and cosine/sine IPD components.

## 3. Dataset implementation

Implementation:

- scripts/all_pairs_dataset.py

Unit tests:

- tests/test_all_pairs_dataset.py

The dataset loader uses NumPy memory mapping to access
existing feature arrays without loading complete recordings
into RAM.

Acoustic and spatial features are concatenated dynamically
when a sequence is requested.

No additional combined feature arrays are stored on disk.

## 4. Sequence configuration

- Frame interval: 10 ms
- Sequence length: 200 frames
- Sequence duration: 2 seconds
- Training stride: 100 frames
- Development stride: 200 frames
- Training overlap: 50 percent
- Development overlap: 0 percent

The original windowing policy is retained.

## 5. Normalization and padding

Acoustic features are normalized using the original
training-only mean and standard deviation vectors.

IPD features retain their original scaling.

Incomplete sequences at meeting boundaries are padded
as follows:

- Feature padding: 0
- Label padding: -100
- Valid-frame mask padding: False

Original invalid-frame masks are preserved.

## 6. Dataset validation results

| Parameter | M2-A | M4-A |
|---|---:|---:|
| Training meetings | 72 | 72 |
| Development meetings | 12 | 12 |
| Training sequences | 126727 | 126727 |
| Development sequences | 9951 | 9951 |
| Input dimensions | 3664 | 3712 |
| Valid training frames | 12147428 | 12147428 |
| Valid development frames | 1920947 | 1920947 |

Both configurations passed real-data validation.

## 7. Batch validation

Batch size: 8

M2-A:

- Features: (8, 200, 3664)
- Labels: (8, 200)
- Valid-frame mask: (8, 200)

M4-A:

- Features: (8, 200, 3712)
- Labels: (8, 200)
- Valid-frame mask: (8, 200)

Both configurations passed the sampled batch finiteness
and dimensionality checks.

## 8. Unit test coverage

The synthetic unit tests cover:

- M2-A feature dimensions and normalization.
- M4-A feature dimensions and normalization.
- Label and valid-frame mask consistency.
- Training and development window strides.
- End-of-meeting padding.
- Memory mapping and tensor data types.
- Rejection of mismatched feature frame counts.

Run the tests using:

    python -m unittest discover -s tests -p "test_all_pairs_dataset.py" -v

## 9. Next stage

Implement a common training script for M2-A and M4-A
using the existing SpeechTCN architecture and training engine.

Perform smoke tests and benchmark training speed before
starting the three-seed experiments.

No model performance improvement is claimed at this stage.
