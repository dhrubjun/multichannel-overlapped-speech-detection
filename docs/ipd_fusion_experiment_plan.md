# Extended IPD and Feature Fusion Experiment Plan

## Research Questions

1. Does increasing microphone pair coverage improve
   overlapped speech detection?

2. Can separate acoustic and spatial feature projections
   improve the use of IPD information?

3. Can learnable gated fusion improve performance compared
   with direct feature concatenation?

## Experimental Configurations

| Model | Acoustic features | IPD pairs | Fusion |
|---|---|---:|---|
| M2 | Log-Mel | 4 | Concatenation |
| M2-A | Log-Mel | 28 | Concatenation |
| M4 | Pyannote | 4 | Concatenation |
| M4-A | Pyannote | 28 | Concatenation |
| M4-B | Pyannote | 28 | Separate projections |
| M4-C | Pyannote | 28 | Gated fusion |

## Existing Development Benchmarks

| Model | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|
| M2 | 0.7058 | 0.6347 | 0.7849 |
| M3 | 0.7575 | 0.6723 | 0.8205 |
| M4 | 0.7599 | 0.6803 | 0.8235 |

## Existing Test Benchmarks

| Model | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|
| M2 | 0.6883 | 0.5966 | 0.7722 |
| M3 | 0.7677 | 0.6805 | 0.8225 |
| M4 | 0.7665 | 0.6896 | 0.8257 |

## Controlled Training Protocol

- Dataset: 72 training, 12 development, 12 test meetings.
- Sequence length: 200 frames.
- Training stride: 100 frames.
- Development stride: 200 frames.
- Batch size: 8.
- Optimizer: AdamW.
- Learning rate: 0.001.
- Weight decay: 0.0001.
- Maximum epochs: 20.
- Early stopping patience: 5.
- Loss: Unweighted cross-entropy.
- Invalid frames excluded from training and evaluation.
- Checkpoint selection: Pooled development overlap AP.
- Random seeds: 42, 43 and 44.

## Implementation Strategy

Use memory-mapped feature arrays and dynamically combine
acoustic and spatial features for each training window.

Avoid storing duplicate combined feature arrays.

Reuse the existing SpeechTCN training and evaluation
pipeline wherever possible.

Preserve existing acoustic feature normalization and IPD
scaling for the initial concatenation experiments.

## Evaluation Metrics

- Overlap average precision.
- Overlap F1.
- Overlap precision.
- Overlap recall.
- Macro-F1.
- Confusion matrix.
- Trainable parameter count.
- Training time per epoch.

Report mean and sample standard deviation across three seeds.

## Experimental Controls

The development set will be used for architecture selection
and checkpoint selection.

Parameter counts will be recorded because increasing input
dimensions may also increase model capacity.

The existing test set has already been evaluated for M1-M4.
New test results therefore represent a follow-up comparison,
not an entirely untouched independent evaluation.

No new model will be selected or tuned using test results.

## Execution Order

- [x] Implement all-pair IPD extraction.
- [x] Extract features for 96 meetings.
- [x] Validate extracted features.
- [ ] Validate multimodal feature alignment.
- [ ] Implement M2-A.
- [ ] Implement M4-A.
- [ ] Perform smoke tests.
- [ ] Benchmark training time and memory usage.
- [ ] Train initial concatenation models.
- [ ] Implement and evaluate improved fusion models.
- [ ] Compare development performance.
- [ ] Evaluate selected configurations on the test set.
- [ ] Document results and limitations.
