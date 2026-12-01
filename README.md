# Deep Learning for Multichannel Overlapped Speech Detection

A KU Leuven Deep Learning course project investigating three-class speech-state detection using spectral, spatial, and pretrained neural audio features.

## Research Objective

Determine whether inter-channel phase difference (IPD) features improve overlapping-speech detection compared with single-channel spectral features and pretrained Pyannote representations.

Audio is classified every 10 ms into:

- Class 0: No annotated speech

- Class 1: Single-speaker speech

- Class 2: Overlapping speech (two or more speakers)

## Dataset

We use 96 meetings from the AMI Meeting Corpus, including Edinburgh (ES) and Idiap (IS) recordings.

| Split | Meetings | Valid frames |
|---|---:|---:|
| Training | 72 | 12,147,428 |
| Development | 12 | 1,920,947 |
| Test | 12 | 2,270,411 |

All 12 held-out test meetings have been evaluated using development-selected checkpoints.

The AMI dataset and generated feature arrays are not distributed in this repository.

## Models

All four models use a Temporal Convolutional Network (SpeechTCN) for frame-wise classification.

| Model | Input features | Dimensions | Status |
|---|---|---:|---|
| M1 | Log-Mel | 80 | Complete |
| M2 | Log-Mel + IPD | 336 or 592 | Complete |
| M3 | Frozen Pyannote representations | 128 | Complete |
| M4 | Frozen Pyannote + IPD | 640 | Complete |

### M1: Single-Channel Baseline

Uses 80 log-Mel spectral features extracted from microphone 01.

### M2: Multichannel Spatial Features

Combines 80 log-Mel features with inter-channel phase difference (IPD), represented using cosine and sine.

Evaluated configurations include two microphone pairs with 64 or 128 frequency bins and four pairs with 64 bins.

### M3: Pretrained Pyannote Features

Uses 128-dimensional intermediate representations from frozen Pyannote Segmentation 3.0.

### M4: Pyannote + IPD

Combines the 128-dimensional Pyannote features with 512 IPD features from four microphone pairs.

M4 builds combined feature windows dynamically using existing M2 and M3 arrays.

## Development Results

Mean results across three random seeds (42, 43, 44).

| Model | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|
| M1 | 0.5735 | 0.5187 | 0.7411 |
| M2 (4 pairs, 64 bins) | 0.7058 | 0.6347 | 0.7849 |
| M3 | 0.7575 | 0.6723 | 0.8205 |
| M4 | 0.7599 | 0.6803 | 0.8235 |

M4 achieved the highest development scores, although the improvement over M3 was small.

These results are from development data, not held-out test data.

## Training Protocol

- Sequence length: 200 frames (2 seconds)

- Training stride: 100 frames

- Development stride: 200 frames

- Optimizer: AdamW

- Learning rate: 0.001

- Weight decay: 0.0001

- Batch size: 8

- Maximum epochs: 20

- Early stopping patience: 5

- Loss: Unweighted cross-entropy, excluding invalid frames

- Checkpoint selection: Pooled development overlap AP

- Random seeds: 42, 43, 44

## Repository Structure

- `src/`: Models, features, dataset handling, training and evaluation

- `scripts/`: Dataset preparation, feature extraction, training and analysis

- `tests/`: Automated tests

- `docs/`: Experiment methodology and results

- `docs/results/`: CSV summaries

## Experiment Reports

- [M1 Official Results](docs/m1_official_expanded_baseline_results.md)

- [M2 Four-Pair Results](docs/m2_4pair64_official_results.md)

- [M3 Pyannote Results](docs/m3_pyannote_official_results.md)

- [M4 Pyannote + IPD Results](docs/m4_pyannote_ipd_official_results.md)

## Final Held-Out Test Results

| Model | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|
| M1 | 0.5482 | 0.4462 | 0.7152 |
| M2 | 0.6883 | 0.5966 | 0.7722 |
| M3 | **0.7677** | 0.6805 | 0.8225 |
| M4 | 0.7665 | **0.6896** | **0.8257** |

Values are means across three seeds.

[Full test evaluation](docs/final_test_evaluation.md)

## Important Limitations

Pyannote Segmentation 3.0 was pretrained using AMI data. Potential overlap between its pretraining data and the evaluation recordings must be considered when interpreting M3 and M4 results.

The held-out test set was used for final evaluation only, without test-based model tuning.

## Project Status

Completed:

- AMI dataset preparation and label validation

- M1, M2, M3 and M4 feature pipelines

- Three-seed development evaluations

- Experiment result documentation

Remaining:

- Common held-out test evaluation

- Per-meeting comparison

- Final research report

## Repository

https://github.com/dhrubjun/multichannel-overlapped-speech-detection
