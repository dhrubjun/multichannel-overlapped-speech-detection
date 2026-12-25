# M2 Fusion: Three-Seed Development Results

## 1. Objective

This experiment evaluates alternative methods of combining
80-dimensional Log-Mel features and 512-dimensional PCA-IPD
features derived from all 28 microphone pairs.

The objective is to determine whether learned projection or
adaptive gated fusion improves overlapped speech detection
relative to direct feature concatenation.

## 2. Model configurations

| Model | Fusion method | Input dimension | Fused dimension | Parameters |
|---|---|---:|---:|---:|
| M2-PCA | Direct concatenation | 592 | 592 | 161667 |
| M2-B | Learned projection and concatenation | 592 | 256 | 216195 |
| M2-C | Adaptive gated fusion | 592 | 128 | 240899 |

All models use the SpeechTCN backbone.

## 3. Experimental protocol

- Dataset: AMI official ES/IS split
- Training meetings: 72
- Development meetings: 12
- Test meetings: 12
- Training valid frames: 12147428
- Development valid frames: 1920947
- Training sequences: 126727
- Development sequences: 9951
- Sequence length: 200 frames
- Training stride: 100 frames
- Development stride: 200 frames
- Seeds: 42, 43 and 44
- Hidden channels: 64
- Kernel size: 3
- Dilations: 1, 2, 4, 8 and 16
- Dropout: 0.1
- Receptive field: 125 frames
- Optimizer: AdamW
- Learning rate: 0.001
- Weight decay: 0.0001
- Batch size: 8
- Maximum epochs: 20
- Early-stopping patience: 5
- Checkpoint criterion: maximum development overlap AP
- CPU threads: 4
- DataLoader workers: 0

The training-only PCA transformation reduces the original
3584-dimensional spatial representation to 512 dimensions.

PCA is fitted without whitening using 100000 reproducibly
sampled valid frames from the 72 training meetings.

The retained cumulative explained variance is 61.2520%.

PCA artifact SHA256:

62de3f3780c40017e5e62903028cf2e909e6977eefe37f15a67a918e36baf7fa

The recorded data split, normalization, PCA provenance and
training protocol match the earlier M2-PCA experiments.

Test meetings are excluded from training and checkpoint selection
according to the experiment configurations.

## 4. Individual development results

| Model | Seed | Epochs | Best epoch | AP | Overlap F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| M2-B | 42 | 10 | 5 | 0.690123 | 0.546456 | 0.757543 |
| M2-B | 43 | 11 | 6 | 0.688372 | 0.627186 | 0.776994 |
| M2-B | 44 | 9 | 4 | 0.685783 | 0.590271 | 0.771131 |
| M2-C | 42 | 10 | 5 | 0.659489 | 0.564334 | 0.761035 |
| M2-C | 43 | 11 | 6 | 0.680732 | 0.622869 | 0.773269 |
| M2-C | 44 | 11 | 6 | 0.632569 | 0.571219 | 0.756870 |

All metrics are reported at the checkpoint selected using
development overlap AP.

All six experiments completed through early stopping.

## 5. Three-seed aggregate results

Values are mean +/- sample standard deviation.

| Metric | M2-PCA | M2-B | M2-C |
|---|---:|---:|---:|
| Overlap AP | 0.718725 +/- 0.008284 | 0.688093 +/- 0.002183 | 0.657596 +/- 0.024137 |
| Overlap F1 | 0.623673 +/- 0.057439 | 0.587971 +/- 0.040414 | 0.586141 +/- 0.031994 |
| Macro F1 | 0.780841 +/- 0.018513 | 0.768556 +/- 0.009978 | 0.763725 +/- 0.008524 |
| Overlap precision | 0.814121 | 0.822529 | 0.768379 |
| Overlap recall | 0.516668 | 0.462054 | 0.475907 |

## 6. Training efficiency

| Model | Total epochs | Total hours | Mean epoch duration (min) |
|---|---:|---:|---:|
| M2-PCA | 36 | 9.45 | 15.75 |
| M2-B | 30 | 5.29 | 10.58 |
| M2-C | 32 | 5.64 | 10.57 |

The six new experiments required approximately 10.93 hours
across 62 training epochs.

Runtime measurements are specific to the local CPU and storage
configuration and may be affected by caching and system load.

## 7. Discussion

M2-PCA achieves higher overlap AP, overlap F1 and macro F1
than M2-B and M2-C.

Relative to M2-PCA, learned projection reduces overlap AP
by 3.06 percentage points, while gated fusion reduces
overlap AP by 6.11 percentage points.

The original four-pair M2 configuration remains stronger
in terms of overlap F1 and macro F1.

The results suggest that additional learned compression
and gated mixing do not improve the Log-Mel-based
configuration under the tested settings.

Possible explanations include loss of useful spatial
information during additional dimensionality reduction
and reduced separation between complementary acoustic
and spatial representations.

These explanations remain hypotheses. The projection
dimensions and fusion mechanisms change simultaneously,
so their individual effects cannot be isolated.

## 8. Consolidated development comparison

| Model | Overlap AP | Overlap F1 | Macro F1 |
|---|---:|---:|---:|
| M1 | 0.5735 | 0.5187 | 0.7411 |
| M2 | 0.7058 | 0.6347 | 0.7849 |
| M2-PCA | 0.7187 | 0.6237 | 0.7808 |
| M2-B | 0.6881 | 0.5880 | 0.7686 |
| M2-C | 0.6576 | 0.5861 | 0.7637 |
| M3 | 0.7575 | 0.6723 | 0.8205 |
| M4 | 0.7599 | 0.6803 | 0.8235 |
| M4-PCA | 0.7621 | 0.6784 | 0.8217 |
| M4-B | 0.7632 | 0.6773 | 0.8224 |
| M4-C | 0.7599 | 0.6692 | 0.8199 |

The table presents descriptive three-seed means.
Statistical significance has not been established.

## 9. Reproducibility

Experiment configurations, training histories, summaries,
smoke-test records, runtime benchmarks and aggregate results
are available in:

results/m2_fusion_development/

Checkpoint hashes are recorded in:

results/m2_fusion_development/checkpoint_manifest.json

The archived summaries and training histories have been
checked for consistency. Actual checkpoint loading and
inference validation remain part of the final evaluation.

## 10. Conclusion

Direct concatenation achieves the best development AP
among the tested Log-Mel-based fusion configurations.

Alternative fusion methods do not provide consistent
improvements across acoustic feature families.

Final test evaluation is required before drawing
conclusions about generalization performance.
