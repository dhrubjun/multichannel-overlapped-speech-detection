# Deep Learning for Multichannel Overlapped Speech Detection

A KU Leuven Deep Learning course project investigating
frame-wise overlapping speech detection using spectral,
spatial and pretrained neural audio representations.

## Research objectives

This project investigates the following questions:

1. Do spatial inter-channel phase difference (IPD) features
   improve overlapped speech detection compared with
   single-channel Log-Mel features?
2. How do pretrained Pyannote representations compare
   with conventional spectral features?
3. Does expanding spatial feature extraction from four
   to all 28 microphone pairs improve performance after
   PCA compression?
4. Can learned projection or adaptive gated fusion improve
   acoustic-spatial feature integration compared with
   direct concatenation?

## Classification task

Audio is classified at a temporal resolution of 10 ms
into three speech states:

| Class | Speech state |
|---|---|
| 0 | No annotated speech |
| 1 | Single-speaker speech |
| 2 | Overlapping speech (two or more speakers) |

Invalid and padded frames are excluded from training
loss and evaluation metrics.

## Dataset

The experiments use 96 ES/IS meetings from the
[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/).

| Split | Meetings | Valid frames |
|---|---:|---:|
| Training | 72 | 12,147,428 |
| Development | 12 | 1,920,947 |
| Test | 12 | 2,270,411 |
| **Total** | **96** | **16,338,786** |

The same meeting partition, frame labels and valid-frame
masks are preserved across the model comparisons.

## Feature representations

| Representation | Dimensions |
|---|---:|
| Log-Mel spectral features | 80 |
| Frozen Pyannote representations | 128 |
| Four-pair IPD | 512 |
| All-pair IPD | 3,584 |
| All-pair PCA-IPD | 512 |

The eight-channel microphone array provides 28 unique
microphone pairs.

For each pair, IPD is represented using cosine and sine
components across 64 selected frequency bins.

The complete spatial representation therefore contains:

28 x 64 x 2 = 3,584 features per frame.

Randomized PCA reduces this representation from 3,584
to 512 dimensions.

PCA is fitted using 100,000 reproducibly sampled valid
frames from the 72 training meetings only.

The transformation uses seed 42, without whitening.

| PCA components | Cumulative explained variance |
|---:|---:|
| 64 | 28.64% |
| 128 | 37.83% |
| 256 | 48.62% |
| 512 | 61.25% |

All-pair feature extraction, PCA transformation and
frame alignment were validated across all 96 meetings.

![PCA explained variance](docs/figures/final_extended_evaluation/01_pca_explained_variance.png)

## Model architectures

Ten model configurations are evaluated using three
random seeds: 42, 43 and 44.

All configurations use the SpeechTCN temporal
classification backbone.

| Model | Acoustic features | Spatial features | Fusion | TCN input dimensions |
|---|---|---|---|---:|
| M1 | Log-Mel | None | None | 80 |
| M2 | Log-Mel | Four-pair IPD | Direct | 592 |
| M2-PCA | Log-Mel | All-pair PCA-IPD | Direct | 592 |
| M2-B | Log-Mel | All-pair PCA-IPD | Learned projection | 256 |
| M2-C | Log-Mel | All-pair PCA-IPD | Adaptive gated | 128 |
| M3 | Pyannote | None | None | 128 |
| M4 | Pyannote | Four-pair IPD | Direct | 640 |
| M4-PCA | Pyannote | All-pair PCA-IPD | Direct | 640 |
| M4-B | Pyannote | All-pair PCA-IPD | Learned projection | 256 |
| M4-C | Pyannote | All-pair PCA-IPD | Adaptive gated | 128 |

### SpeechTCN backbone

SpeechTCN performs temporal frame-wise classification
using residual dilated convolutional blocks.

- Hidden channels: 64
- Residual blocks: 5
- Kernel size: 3
- Dilation factors: 1, 2, 4, 8, 16
- Dropout: 0.1
- Receptive field: 125 frames
- Output classes: 3

### Acoustic-spatial fusion methods

**Direct concatenation**

Acoustic and spatial feature vectors are concatenated
before entering SpeechTCN.

**Learned projection**

The acoustic and spatial branches are independently
projected into 128-dimensional representations using
trainable linear layers and ReLU activations.

The projected representations are concatenated to
produce a 256-dimensional TCN input.

**Adaptive gated fusion**

The projected acoustic and spatial branches are
combined using a learned sigmoid gate:

```
fused = alpha * acoustic + (1 - alpha) * spatial
```

The fused representation contains 128 dimensions.

## Training protocol

| Parameter | Value |
|---|---|
| Sequence length | 200 frames (2 seconds) |
| Training stride | 100 frames |
| Evaluation stride | 200 frames |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 8 |
| Maximum epochs | 20 |
| Early stopping patience | 5 |
| Gradient clipping | 1.0 |
| Loss | Masked, unweighted cross-entropy |
| Checkpoint selection | Highest pooled development overlap AP |
| Random seeds | 42, 43, 44 |

Acoustic features are normalized using statistics
computed from the training partition only.

The PCA-IPD features are centered through PCA and
are not whitened or independently standardized.

## Development results

Values are mean overlap average precision (AP)
and sample standard deviation across three seeds.

| Model | Overlap AP |
|---|---:|
| M1 | 0.5735 +/- 0.0080 |
| M2 | 0.7058 +/- 0.0031 |
| M2-PCA | 0.7187 +/- 0.0083 |
| M2-B | 0.6881 +/- 0.0022 |
| M2-C | 0.6576 +/- 0.0241 |
| M3 | 0.7575 +/- 0.0015 |
| M4 | 0.7599 +/- 0.0010 |
| M4-PCA | 0.7621 +/- 0.0022 |
| M4-B | 0.7632 +/- 0.0012 |
| M4-C | 0.7599 +/- 0.0017 |

All 18 additional model checkpoints passed independent
development evaluation before test evaluation.

![Development performance](docs/figures/final_extended_evaluation/02_development_ap.png)

## Final test results

Values represent mean +/- sample standard deviation
across seeds 42, 43 and 44.

| Model | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|
| M1 | 0.5482 +/- 0.0311 | 0.4462 +/- 0.0462 | 0.7152 +/- 0.0178 |
| M2 | 0.6883 +/- 0.0059 | 0.5966 +/- 0.0209 | 0.7722 +/- 0.0092 |
| M2-PCA | 0.7022 +/- 0.0149 | 0.5887 +/- 0.0658 | 0.7721 +/- 0.0224 |
| M2-B | 0.6765 +/- 0.0056 | 0.5478 +/- 0.0401 | 0.7586 +/- 0.0132 |
| M2-C | 0.6523 +/- 0.0298 | 0.5386 +/- 0.0391 | 0.7531 +/- 0.0138 |
| M3 | 0.7677 +/- 0.0002 | 0.6805 +/- 0.0042 | 0.8225 +/- 0.0022 |
| M4 | 0.7665 +/- 0.0025 | **0.6896 +/- 0.0053** | **0.8257 +/- 0.0017** |
| M4-PCA | **0.7705 +/- 0.0003** | 0.6841 +/- 0.0056 | 0.8241 +/- 0.0004 |
| M4-B | 0.7705 +/- 0.0009 | 0.6799 +/- 0.0125 | 0.8228 +/- 0.0045 |
| M4-C | 0.7701 +/- 0.0013 | 0.6776 +/- 0.0148 | 0.8229 +/- 0.0060 |

M4-PCA achieves the numerically highest mean test AP.
M4 achieves the highest mean overlap F1 and Macro-F1.

Full-precision results are available in the
[final evaluation directory](docs/results/final_extended_evaluation/).

![Final test performance](docs/figures/final_extended_evaluation/03_test_performance.png)

## Key findings

- Spatial IPD features improve overlap detection
  compared with the Log-Mel-only baseline.

- Pretrained Pyannote-based configurations achieve
  higher mean test performance than Log-Mel-based
  configurations.

- All-pair PCA-IPD increases mean test overlap AP by
  approximately 1.39 percentage points for M2-PCA
  and 0.41 percentage points for M4-PCA relative to
  their original four-pair configurations.

- These AP improvements are not accompanied by
  corresponding improvements in overlap F1.

- Learned projection and adaptive gated fusion
  do not consistently outperform direct concatenation.

- The dominant classification error is overlapped
  speech being predicted as single-speaker speech.

- Adaptive fusion exhibits considerable gate
  saturation, but this does not establish a causal
  explanation for model performance.

## Diagnostic analyses

The final evaluation includes:

- Precision-recall analysis for the six PCA variants.
- Normalized confusion matrices for all ten models.
- Meeting-level performance across all 12 test meetings.
- Class-conditioned adaptive fusion gate analysis.
- Acoustic and spatial branch magnitude analysis.
- Gate saturation analysis.
- Training duration and parameter comparisons.

[All final figures](docs/figures/final_extended_evaluation/)

## Repository structure

```
src/
    Model architectures, features, datasets,
    training and evaluation components

scripts/
    Dataset preparation, feature extraction,
    PCA, training, evaluation and diagnostics

tests/
    Automated regression tests

docs/
    Methodology, experimental reports,
    reproducibility instructions and limitations

docs/results/
    Recorded experimental results and summaries

docs/figures/
    Generated figures and source manifests
```

## Experiment documentation

### Original experiments

- [M1 Log-Mel baseline](docs/m1_official_expanded_baseline_results.md)
- [M2 four-pair IPD](docs/m2_4pair64_official_results.md)
- [M3 Pyannote](docs/m3_pyannote_official_results.md)
- [M4 Pyannote + IPD](docs/m4_pyannote_ipd_official_results.md)
- [Original four-model test evaluation](docs/final_test_evaluation.md)

### Extended experiments

- [All-pair IPD extraction](docs/all_pairs_ipd_extraction.md)
- [All-pair feature readiness](docs/all_pairs_feature_readiness.md)
- [Preliminary uncompressed IPD experiments](docs/all_pairs_preliminary_results.md)
- [M2-PCA methodology](docs/m2_pca_methodology.md)
- [M2 fusion architectures](docs/m2_fusion_architectures.md)
- [M4 fusion architectures](docs/pca_fusion_architectures.md)
- [M2-PCA three-seed results](docs/m2_pca_three_seed_results.md)
- [M2 fusion three-seed results](docs/m2_fusion_three_seed_results.md)
- [M4 fusion three-seed results](docs/pca_fusion_three_seed_results.md)
- [Final ten-model evaluation](docs/final_extended_test_evaluation.md)
- [Fusion gate analysis](docs/fusion_gate_analysis.md)

## Reproducibility

See the [consolidated reproducibility guide](docs/REPRODUCIBILITY.md)
for the feature preparation, training, evaluation,
regression testing and figure-generation procedures.

The AMI audio recordings, generated feature arrays,
PCA transformation artifacts, model checkpoints and
individual frame probabilities are stored locally
and are not distributed in this repository.

## Limitations

- Pyannote Segmentation 3.0 may have encountered
  AMI recordings during pretraining.

- Only three random seeds are used per configuration.
  Sample standard deviations do not represent
  confidence intervals over independent meetings.

- The effects of increased microphone-pair coverage
  and PCA compression are not separately isolated.

- The alternative fusion architectures also change
  representation dimensions and parameter counts.

- Small differences between Pyannote-based models
  do not establish statistically significant improvements.

- The original test results were examined before the
  extended experiments. The test partition is therefore
  not a previously unseen external validation dataset.

- Gate coefficients and branch norms are not causal
  measures of feature importance.

- Observed training times depend on hardware,
  storage performance and the number of epochs.

## Project status

- [x] Official AMI partition and label validation
- [x] Original M1, M2, M3 and M4 experiments
- [x] All 28 microphone pairs feature extraction
- [x] PCA fitting and transformation
- [x] Alternative fusion architectures
- [x] 30 completed comparative training runs
- [x] Development and test evaluations
- [x] Per-meeting and classification error analysis
- [x] Adaptive fusion diagnostics
- [x] Final evaluation figures
- [ ] Final academic report

