# Final held-out test error analysis: M1 to M4

## Protocol

- 12 held-out AMI meetings, 2,270,411 valid frames per seed
- Frozen checkpoints selected by development overlap AP, with unchanged argmax predictions
- Confusion matrix rows: reference label; columns: predicted label
- Classes: 0=no annotated speech, 1=single speaker, 2=overlap
- All metrics computed on valid, non-padded, non-overlapping 200-frame windows
- Test analysis is diagnostic only; no threshold or model tuning

## Pooled test results, mean across selected seeds

| Model | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|
| M1 | 0.5482 | 0.4462 | 0.7152 |
| M2 | 0.6883 | 0.5966 | 0.7722 |
| M3 | 0.7677 | 0.6805 | 0.8225 |
| M4 | 0.7665 | 0.6896 | 0.8257 |

## Class-wise pooled precision, recall and F1

### M1

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| no_speech | 0.8235 | 0.7659 | 0.7915 |
| single_speaker | 0.8749 | 0.9439 | 0.9079 |
| overlap | 0.7302 | 0.3240 | 0.4462 |

### M2

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| no_speech | 0.8281 | 0.7793 | 0.8019 |
| single_speaker | 0.8914 | 0.9465 | 0.9181 |
| overlap | 0.8159 | 0.4719 | 0.5966 |

### M3

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| no_speech | 0.8495 | 0.8601 | 0.8545 |
| single_speaker | 0.9227 | 0.9426 | 0.9325 |
| overlap | 0.7783 | 0.6049 | 0.6805 |

### M4

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| no_speech | 0.8448 | 0.8663 | 0.8553 |
| single_speaker | 0.9268 | 0.9379 | 0.9323 |
| overlap | 0.7592 | 0.6322 | 0.6896 |

## Paired M4 minus M3 meeting-level comparison

Positive values mean M4 is higher for that metric. Each meeting value is averaged across matched random seeds.

| Meeting | Δ overlap AP | Δ overlap F1 |
|---|---:|---:|
| ES2004a | -0.0020 | +0.0121 |
| ES2004b | -0.0022 | +0.0294 |
| ES2004c | -0.0061 | +0.0084 |
| ES2004d | -0.0047 | +0.0015 |
| ES2014a | +0.0109 | +0.0340 |
| ES2014b | -0.0004 | +0.0049 |
| ES2014c | -0.0089 | +0.0114 |
| ES2014d | +0.0014 | +0.0136 |
| IS1009a | +0.0016 | +0.0053 |
| IS1009b | +0.0005 | +0.0046 |
| IS1009c | +0.0010 | +0.0040 |
| IS1009d | +0.0013 | +0.0019 |

## Interpretation notes

Differences reflect test-set predictions of fixed trained models, not evidence that any particular acoustic property caused the errors.
The pretrained Pyannote backbone may have seen AMI recordings during pretraining; this limits claims of fully unseen-data generalization.

## Outputs

- `class_metrics.csv`: pooled per-class precision, recall, F1 and supports for each model and seed
- `confusion_matrices.csv`: full 3×3 pooled counts for each model and seed
- `per_meeting_class_metrics.csv`: class metrics by meeting
- `per_meeting_confusion.csv`: meeting-level confusion counts
- `m3_m4_meeting_deltas.csv`: matched-seed comparisons
