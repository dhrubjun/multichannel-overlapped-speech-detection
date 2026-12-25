# Extended AMI Overlapped Speech Detection Evaluation

## 1. Objective

This extended evaluation addresses two points of feedback
received during the project poster presentation:

1. Investigate spatial features derived from all 28
   microphone pairs of the eight-channel array.
2. Investigate alternative acoustic-spatial fusion methods.

The original four-model evaluation is extended to ten
model configurations, each evaluated using three seeds.

## 2. Dataset and evaluation protocol

- Dataset: AMI ES/IS official partition
- Total meetings: 96
- Training meetings: 72
- Development meetings: 12
- Test meetings: 12
- Training valid frames: 12147428
- Development valid frames: 1920947
- Test valid frames: 2270411
- Seeds: 42, 43 and 44
- Sequence length: 200 frames
- Evaluation stride: 200 frames
- Checkpoint selection: highest development overlap AP
- Classification: three-class argmax
- Metrics: pooled overlap AP, overlap F1, macro F1,
  overlap precision and overlap recall

The six extended configurations reuse the existing
SpeechTCN backbone and the original evaluation protocol.

No additional training or threshold optimization was
performed during test evaluation.

## 3. Spatial feature processing

The all-pair IPD representation contains 3584 dimensions:

28 microphone pairs x 64 frequency bins x 2 phase components.

Randomized PCA reduces the representation to 512 dimensions.

PCA was fitted on 100000 reproducibly sampled valid frames
from the 72 training meetings, using seed 42 without whitening.

The 512-dimensional representation retains 61.2520 percent
of the original variance.

Feature extraction and transformation were validated across
all 96 meetings.

## 4. Model configurations

| Model | Acoustic features | Spatial features | Fusion |
|---|---|---|---|
| M1 | Log-Mel | None | None |
| M2 | Log-Mel | Four-pair IPD | Direct |
| M2-PCA | Log-Mel | All-pair PCA-IPD | Direct |
| M2-B | Log-Mel | All-pair PCA-IPD | Learned projection |
| M2-C | Log-Mel | All-pair PCA-IPD | Adaptive gated |
| M3 | Pyannote | None | None |
| M4 | Pyannote | Four-pair IPD | Direct |
| M4-PCA | Pyannote | All-pair PCA-IPD | Direct |
| M4-B | Pyannote | All-pair PCA-IPD | Learned projection |
| M4-C | Pyannote | All-pair PCA-IPD | Adaptive gated |

## 5. Development checkpoint verification

All 18 additional checkpoints passed development
verification before test evaluation.

Each development evaluation covered 1920947 valid frames.

The maximum absolute reproduction error across the
verified development metrics was:

2.65015787093148e-11

The original checkpoint selection procedure was preserved.

## 6. Final test results

Values represent mean +/- sample standard deviation
across seeds 42, 43 and 44.

| Model | Overlap AP | Overlap F1 | Macro F1 |
|---|---:|---:|---:|
| M1 | 0.5482 +/- 0.0311 | 0.4462 +/- 0.0462 | 0.7152 +/- 0.0178 |
| M2 | 0.6883 +/- 0.0059 | 0.5966 +/- 0.0209 | 0.7722 +/- 0.0092 |
| M2-PCA | 0.7022 +/- 0.0149 | 0.5887 +/- 0.0658 | 0.7721 +/- 0.0224 |
| M2-B | 0.6765 +/- 0.0056 | 0.5478 +/- 0.0401 | 0.7586 +/- 0.0132 |
| M2-C | 0.6523 +/- 0.0298 | 0.5386 +/- 0.0391 | 0.7531 +/- 0.0138 |
| M3 | 0.7677 +/- 0.0002 | 0.6805 +/- 0.0042 | 0.8225 +/- 0.0022 |
| M4 | 0.7665 +/- 0.0025 | 0.6896 +/- 0.0053 | 0.8257 +/- 0.0017 |
| M4-PCA | 0.7705 +/- 0.0003 | 0.6841 +/- 0.0056 | 0.8241 +/- 0.0004 |
| M4-B | 0.7705 +/- 0.0009 | 0.6799 +/- 0.0125 | 0.8228 +/- 0.0045 |
| M4-C | 0.7701 +/- 0.0013 | 0.6776 +/- 0.0148 | 0.8229 +/- 0.0060 |

Highest mean test overlap AP: M4-PCA.

Highest mean test overlap F1: M4.

Highest mean test macro F1: M4.

Full-precision results are available in the accompanying CSV files.

## 7. Effect of all-pair PCA-IPD

M2-PCA improves mean test overlap AP from 0.688331
to 0.702234 relative to the original M2.

This corresponds to an absolute improvement of approximately
1.39 percentage points.

M4-PCA improves mean test overlap AP from 0.766459
to 0.770527 relative to the original M4.

This corresponds to an absolute improvement of approximately
0.41 percentage points.

However, overlap F1 decreases by approximately 0.78 and
0.56 percentage points respectively.

The all-pair PCA representation improves overlap ranking,
but does not consistently improve the three-class
classification decisions.

Microphone-pair coverage and spatial feature representation
change simultaneously. Their individual effects cannot
be isolated by these comparisons.

## 8. Effect of alternative fusion architectures

For Log-Mel features, direct concatenation outperforms
learned projection and adaptive gated fusion in terms
of mean overlap AP, overlap F1 and macro F1.

For Pyannote features, the three PCA fusion variants
achieve almost identical mean test overlap AP.

The difference in mean AP between M4-PCA and M4-B
is approximately 0.0000334.

This small descriptive difference does not establish
a meaningful performance advantage.

The alternative fusion architectures also introduce
additional learned dimensionality reduction.

Consequently, their performance differences cannot
be attributed solely to the fusion mechanism.

## 9. Classification error analysis

The test set contains:

| Class | Valid frames | Proportion |
|---|---:|---:|
| No annotated speech | 430964 | 18.98% |
| Single speaker | 1653631 | 72.84% |
| Overlap | 185816 | 8.18% |

The dominant error among the six extended configurations
is the classification of actual overlap frames as
single-speaker speech.

The Pyannote-based PCA models recover a higher proportion
of overlap frames than their corresponding Log-Mel models.

Additional row-normalized confusion matrix statistics are
provided in the accompanying diagnostic CSV.

## 10. Meeting-level analysis

ES2014a produces the lowest mean overlap AP across
all ten evaluated configurations.

M2-PCA achieves approximately 0.4866 AP for ES2014a,
which is higher than the Pyannote-based configurations
for this individual meeting.

This observation suggests that spatial features may
provide complementary information under certain
meeting conditions.

Further acoustic analysis is required to explain
this meeting-specific result.

## 11. Limitations

- Results are based on three random seeds.
- Reported standard deviations describe seed variability,
  not confidence intervals over independent meetings.
- Statistical significance of the small AP improvements
  has not been established.
- The effects of increased microphone-pair coverage and
  PCA compression are not independently isolated.
- Intermediate projection dimensions and fusion mechanisms
  both vary across the extended architectures.
- The frozen Pyannote model may have encountered AMI audio
  during pretraining.
- Original test results were already examined before this
  extended evaluation. This is not a previously unseen
  external validation dataset.
- No further models or thresholds should be selected or
  tuned using these test diagnostics.

## 12. Conclusion

Spatial IPD features improve overlapped speech detection
compared with the Log-Mel-only baseline.

The all-pair PCA-IPD representation provides a modest
improvement in overlap AP for both acoustic feature families.

Pyannote-based configurations achieve higher mean
performance than Log-Mel-based configurations.

Learned projection and gated fusion do not consistently
outperform direct feature concatenation under the
evaluated settings.

M4-PCA achieves the numerically highest mean test AP,
while the original M4 achieves the highest mean overlap
F1 and macro F1.

## 13. Reproducibility

The complete evaluation records and aggregate statistics
are available under:

results/final_extended_evaluation/

The original four-model test evaluation is preserved in:

final_test_evaluation.md

Model checkpoints, individual frame probabilities and
acoustic feature arrays remain outside the Git repository.
