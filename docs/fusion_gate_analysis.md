# Adaptive Gated Fusion Analysis

## 1. Objective

This diagnostic experiment investigates the behavior of
the trained adaptive gates in M2-C and M4-C.

The objective is to examine how acoustic and spatial
representations are combined for no-speech, single-speaker
and overlapping speech frames.

## 2. Experimental protocol

- Models: M2-C and M4-C
- Seeds: 42, 43 and 44
- Partitions: development and test
- Development valid frames: 1920947 per checkpoint
- Test valid frames: 2270411 per checkpoint
- Gate dimension: 128
- Sequence length: 200
- Evaluation stride: 200
- Total diagnostic runs: 12

The frozen checkpoints used in the original extended
evaluation were reused without modification.

Checkpoint hashes, official frame counts, reference label
alignment and class supports were verified.

No model training, threshold optimization or checkpoint
selection was performed during gate analysis.

## 3. Gate formulation

The gated representation is computed as:

z = alpha * p + (1 - alpha) * s

where p and s are projected acoustic and spatial features,
and alpha is a 128-dimensional sigmoid gate.

The mean gate coefficient indicates relative weighting
in the projected feature dimensions.

The relative acoustic branch norm is computed as:

norm(alpha * p) /
[norm(alpha * p) + norm((1 - alpha) * s)]

The branch norm ratio measures relative vector magnitude,
not causal feature importance.

## 4. Mean gate coefficients

Values represent mean +/- sample standard deviation
across the three seeds.

| Model | Reference class | Development | Test |
|---|---|---:|---:|
| M2-C | No speech | 0.5726 +/- 0.0136 | 0.5734 +/- 0.0157 |
| M2-C | Single speaker | 0.5155 +/- 0.0121 | 0.5240 +/- 0.0120 |
| M2-C | Overlap | 0.5043 +/- 0.0251 | 0.5116 +/- 0.0223 |
| M4-C | No speech | 0.7579 +/- 0.0297 | 0.7581 +/- 0.0308 |
| M4-C | Single speaker | 0.6084 +/- 0.0146 | 0.6174 +/- 0.0148 |
| M4-C | Overlap | 0.7651 +/- 0.0118 | 0.7616 +/- 0.0134 |

The class-conditioned patterns are similar across the
development and test partitions.

## 5. Relative branch magnitudes

Test partition, mean relative acoustic branch norm:

| Model | No speech | Single speaker | Overlap |
|---|---:|---:|---:|
| M2-C | 0.3652 | 0.3421 | 0.3342 |
| M4-C | 0.6783 | 0.6066 | 0.6439 |

During overlap, the spatial branch accounts for approximately
66.58 percent of the summed branch norms in M2-C.

In M4-C, the acoustic branch accounts for approximately
64.39 percent of the summed branch norms.

A balanced mean gate does not necessarily produce
equal weighted feature magnitudes.

## 6. Gate saturation

Coefficients below 0.05 or above 0.95 are considered
near saturation.

Test partition, mean saturated coefficient percentages:

| Model | No speech | Single speaker | Overlap |
|---|---:|---:|---:|
| M2-C | 93.36% | 88.95% | 87.55% |
| M4-C | 79.52% | 78.98% | 78.31% |

Both architectures exhibit substantial near-binary
dimension-wise gating.

In M2-C, the mean gate coefficient is approximately
balanced during overlap, despite the high saturation
fraction of individual gate coefficients.

The observed saturation may limit smooth feature mixing.
However, no controlled intervention or training-time gradient
analysis was conducted to establish a causal relationship.

## 7. Discussion

The gated fusion mechanism behaves differently depending
on the acoustic representation.

M2-C has larger relative spatial branch norms, whereas
M4-C has larger relative acoustic branch norms.

The M4-C gate also assigns substantially different mean
acoustic coefficients during single-speaker and overlapping
speech frames.

These observations indicate class-conditioned and
representation-dependent gate behavior.

Nevertheless, the diagnostic findings do not establish
feature importance or explain the performance differences
causally.

Neither gated configuration improves mean test overlap AP
relative to its corresponding directly concatenated
PCA configuration.

## 8. Limitations

- Gate coefficients do not directly measure the importance
  of either input modality.
- The branch norm ratio does not account for vector
  cancellation or downstream network sensitivity.
- Gate saturation was measured after training.
- The analysis does not measure training-time gradients.
- Class-conditioned comparisons use reference labels.
- Test diagnostics are descriptive and must not be used
  for further model or threshold optimization.

## 9. Reproducibility

The analysis implementation is:

scripts/analyze_fusion_gates.py

Regression tests are available in:

tests/test_analyze_fusion_gates.py

Raw diagnostic records and aggregated CSV files are
available under:

docs/results/fusion_gate_analysis/

## 10. Conclusion

Adaptive gated fusion exhibits different behavior for
Log-Mel and pretrained Pyannote representations.

The gates are highly saturated in both architectures,
and their coefficient patterns vary across reference classes.

However, adaptive gated fusion does not consistently
improve overlapped speech detection performance relative
to direct concatenation under the evaluated settings.
