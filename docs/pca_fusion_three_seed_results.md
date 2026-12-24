# PCA Acoustic-Spatial Fusion: Three-Seed Development Results

## 1. Objective

This experiment investigates whether all-pair spatial IPD
features and alternative acoustic-spatial fusion architectures
improve overlapping speech detection.

The experiments address two points of feedback received during
the poster presentation:

1. Extend spatial feature extraction from four microphone pairs
   to all 28 microphone pairs.
2. Investigate alternative methods of combining pretrained
   Pyannote features with spatial IPD features.

## 2. Dataset and feature preparation

- Dataset: AMI Meeting Corpus, official ES/IS split.
- Training meetings: 72.
- Development meetings: 12.
- Test meetings: 12.
- Training valid frames: 12,147,428.
- Development valid frames: 1,920,947.
- Test valid frames: 2,270,411.
- Microphone channels: 8.
- Microphone pairs: 28.
- Selected FFT bins: 64.
- Original IPD dimensions: 3584.
- PCA output dimensions: 512.
- PCA fitting samples: 100,000 valid training frames.
- PCA fitting seed: 42.
- PCA whitening: disabled.
- Cumulative explained variance: 61.2520%.
- Pyannote feature dimensions: 128.

The PCA transformation was fitted using training data only.
The original Pyannote normalization statistics were retained.

All compressed spatial features and Pyannote features were
stored on the internal NVMe SSD to reduce data-loading time.

## 3. Model architectures

| Model | Input dimensions | Fused dimensions | Trainable parameters |
|---|---:|---:|---:|
| M4-PCA | 640 | 640 | 164739 |
| M4-B | 640 | 256 | 222339 |
| M4-C | 640 | 128 | 247043 |

M4-PCA directly concatenates the acoustic and spatial features.

M4-B independently projects each modality to 128 dimensions
using a linear layer followed by ReLU, then concatenates them.

M4-C uses the same independent projection branches followed by
a feature-wise sigmoid gate.

The gated fusion is defined as:

    z = alpha * acoustic + (1 - alpha) * spatial

The gate is initialized to 0.5.

All three models retain the original SpeechTCN temporal backbone.

## 4. Training protocol

- Optimizer: AdamW.
- Learning rate: 0.001.
- Weight decay: 0.0001.
- Gradient clipping: 1.0.
- Batch size: 8.
- Maximum epochs: 20.
- Early stopping patience: 5.
- Sequence length: 200 frames.
- Training stride: 100 frames.
- Development stride: 200 frames.
- Training sequences: 126,727.
- Development sequences: 9,951.
- Loss: unweighted masked cross-entropy.
- Checkpoint selection: pooled development overlap AP.
- Random seeds: 42, 43 and 44.
- Device: CPU.
- CPU threads: 4.
- DataLoader workers: 0.

The same PCA model, official dataset partitions, feature
normalization and training protocol were used across all
nine experiments.

## 5. Smoke-test validation

All three architectures passed real-data smoke tests covering:

- Input and output dimensions.
- Dataset and frame-count validation.
- Forward-pass validation.
- Optimizer updates.
- Projection branch updates where applicable.
- Adaptive gate updates where applicable.
- Checkpoint saving and reloading.

Smoke-test metrics are not used in the final model comparison.

## 6. Runtime benchmarks

Each benchmark used 200 training batches and 200 development
batches with identical seeded data subsets.

| Model | Estimated epoch minutes | Estimated 20-epoch hours |
|---|---:|---:|
| M4-PCA | 8.93 | 2.98 |
| M4-B | 10.91 | 3.64 |
| M4-C | 6.79 | 2.26 |

Benchmark estimates are approximate and may differ from
full-training runtime because of operating system caching,
CPU temperature and other computational overhead.

## 7. Individual development results

Metrics correspond to the checkpoint selected using the
highest pooled development overlap AP.

| Model | Seed | Best epoch | Epochs completed | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| M4-PCA | 42 | 7 | 12 | 0.7634 | 0.6856 | 0.8235 |
| M4-PCA | 43 | 7 | 12 | 0.7634 | 0.6765 | 0.8201 |
| M4-PCA | 44 | 5 | 10 | 0.7595 | 0.6731 | 0.8214 |
| M4-B | 42 | 4 | 9 | 0.7632 | 0.6757 | 0.8219 |
| M4-B | 43 | 4 | 9 | 0.7620 | 0.6832 | 0.8246 |
| M4-B | 44 | 4 | 9 | 0.7644 | 0.6728 | 0.8206 |
| M4-C | 42 | 3 | 8 | 0.7598 | 0.6796 | 0.8233 |
| M4-C | 43 | 3 | 8 | 0.7616 | 0.6709 | 0.8205 |
| M4-C | 44 | 1 | 6 | 0.7583 | 0.6572 | 0.8159 |

All nine experiments completed through early stopping.

## 8. Three-seed performance comparison

Results are reported as mean plus or minus sample standard
deviation across three random seeds.

| Model | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|
| M3 | 0.7575 +/- 0.0015 | 0.6723 +/- 0.0024 | 0.8205 +/- 0.0009 |
| M4 | 0.7599 +/- 0.0010 | 0.6803 +/- 0.0038 | 0.8235 +/- 0.0012 |
| M4-PCA | 0.7621 +/- 0.0022 | 0.6784 +/- 0.0065 | 0.8217 +/- 0.0017 |
| M4-B | 0.7632 +/- 0.0012 | 0.6773 +/- 0.0054 | 0.8224 +/- 0.0020 |
| M4-C | 0.7599 +/- 0.0017 | 0.6692 +/- 0.0113 | 0.8199 +/- 0.0037 |

M4-B achieves the highest mean development overlap AP.
The original M4 retains the highest mean overlap F1
and macro-F1.

## 9. Precision and recall

| Model | Mean precision | Mean recall |
|---|---:|---:|
| M3 | 0.7627 | 0.6013 |
| M4 | 0.7417 | 0.6288 |
| M4-PCA | 0.7604 | 0.6131 |
| M4-B | 0.7574 | 0.6148 |
| M4-C | 0.7766 | 0.5894 |

M4-C achieves the highest precision but the lowest recall
among these configurations.

## 10. Convergence and computational efficiency

| Model | Mean best epoch | Total epochs | Mean epoch minutes | Total hours |
|---|---:|---:|---:|---:|
| M4-PCA | 6.33 | 34 | 13.01 | 7.37 |
| M4-B | 4.00 | 27 | 11.36 | 5.11 |
| M4-C | 2.33 | 22 | 16.32 | 5.98 |

Total completed epochs: 83.

Combined runtime of successful experiments: 18.47 hours.

Interrupted attempts are excluded from these runtime statistics.
Incomplete runs were preserved separately and restarted rather
than resumed from an earlier best checkpoint.

Training histories show earlier development performance
degradation for M4-B and M4-C compared with M4-PCA.
The additional parameters may contribute to overfitting,
although architectural capacity is not established as the sole
cause.

## 11. Findings

1. PCA-compressed all-pair IPD provides a small development
   AP improvement over the original four-pair representation
   when combined with Pyannote features.

2. M4-PCA retains the original M4 parameter count.

3. Independent modality projections achieve the highest mean
   development AP, but do not improve mean overlap F1 over M4.

4. Adaptive gated fusion does not provide a consistent
   improvement over direct concatenation.

5. PCA compression and migration to the internal NVMe SSD
   substantially reduce the practical training runtime.

## 12. Limitations

- Only three random seeds are evaluated.
- The observed improvements in AP are small and have not been
  established as statistically significant.
- The effects of increasing microphone-pair coverage and PCA
  compression have not been isolated.
- Runtime improvements cannot be attributed exclusively to PCA
  because the storage device and model input also changed.
- Pyannote pretraining may include AMI recordings.
- The previously evaluated test partition is retained for
  follow-up comparison rather than treated as an untouched
  external test set.
- No new test-set results are reported in this document.

## 13. Next steps

- Train M2-PCA using Log-Mel and the same PCA-IPD features.
- Complete the three-seed development comparison.
- Evaluate the 12 new development-selected checkpoints.
- Analyse the adaptive fusion gate.
- Perform per-meeting performance comparisons.

## 14. Experimental artifacts

Complete configurations, epoch histories, summaries and
benchmark results are stored in:

    docs/results/pca_fusion_development/

Model checkpoints and generated feature arrays are retained
locally and are not distributed in the repository.
