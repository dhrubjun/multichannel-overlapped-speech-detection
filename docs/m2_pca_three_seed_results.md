# M2-PCA: Three-Seed Development Results

## Objective

Evaluate PCA-compressed IPD features from all 28 microphone
pairs when combined with the original 80-dimensional
Log-Mel representation.

## Experimental configuration

- Dataset: AMI official ES/IS split (72/12/12).
- Log-Mel dimensions: 80.
- PCA-IPD dimensions: 512.
- Combined input dimensions: 592.
- Trainable parameters: 161667.
- Architecture: SpeechTCN.
- PCA whitening: disabled.
- PCA explained variance: 61.2520%.
- Seeds: 42, 43 and 44.
- Optimizer: AdamW.
- Learning rate: 0.001.
- Weight decay: 0.0001.
- Batch size: 8.
- Maximum epochs: 20.
- Early stopping patience: 5.
- Checkpoint selection: development overlap AP.

## Individual results

| Seed | Best epoch | Epochs | AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| 42 | 5 | 10 | 0.7096 | 0.5604 | 0.7604 |
| 43 | 11 | 16 | 0.7258 | 0.6726 | 0.7964 |
| 44 | 5 | 10 | 0.7207 | 0.6380 | 0.7857 |

All three runs completed through early stopping.

## Three-seed mean and sample standard deviation

| Metric | Mean | Sample SD |
|---|---:|---:|
| Overlap AP | 0.7187 | 0.0083 |
| Overlap F1 | 0.6237 | 0.0574 |
| Macro-F1 | 0.7808 | 0.0185 |
| Precision | 0.8141 | 0.0730 |
| Recall | 0.5167 | 0.1039 |
| Development loss | 0.3089 | 0.0058 |

## Comparison with original M2

| Metric | Original M2 | M2-PCA |
|---|---:|---:|
| Overlap AP | 0.7058 | 0.7187 |
| Overlap F1 | 0.6347 | 0.6237 |
| Macro-F1 | 0.7849 | 0.7808 |
| Precision | 0.7902 | 0.8141 |
| Recall | 0.5328 | 0.5167 |
| Parameters | 161667 | 161667 |

M2-PCA improves mean development overlap AP by approximately
1.29 percentage points without increasing model size.

However, overlap F1 decreases by approximately 1.10 percentage
points. Seed-to-seed variability also increases.

The particularly low overlap recall of the AP-selected
seed-42 checkpoint contributes to the reduced mean F1.

## Runtime

| Seed | Completed epochs | Runtime (hours) |
|---|---:|---:|
| 42 | 10 | 2.57 |
| 43 | 16 | 4.60 |
| 44 | 10 | 2.29 |

Total epochs: 36.
Total successful training runtime: 9.45 hours.
Mean epoch runtime: 15.75 minutes.

The earlier uncompressed M2-A experiment required approximately
188.56 minutes for its first epoch.

Runtime differences reflect both PCA dimensionality reduction
and migration from external USB storage to the internal SSD.

## Conclusion

The all-pair PCA representation improves overlap AP relative
to the original four-pair representation, but does not improve
all classification metrics.

Alternative modality projection and gated fusion architectures
will be investigated using the same input features.

## Limitations

- Only three random seeds were evaluated.
- No statistical significance claim is made.
- Increasing microphone-pair coverage and PCA compression
  have not been independently isolated.
- No new test-set performance is reported.
- Runtime comparisons were not performed under strictly
  identical hardware load and storage conditions.

## Experimental artifacts

Complete configurations, epoch histories, summaries, smoke
tests and benchmark results are available under:

    docs/results/m2_pca_development/

Model checkpoints and feature arrays remain local.
