# All-Pair IPD and Pyannote Feature Readiness

## 1. Objective

Prepare and validate the acoustic and spatial features required
for the extended multichannel overlapped speech detection
experiments.

The experiments retain the existing official AMI ES/IS split
and the three-class frame-level classification task.

## 2. Dataset

| Split | Meetings | Valid frames |
|---|---:|---:|
| Training | 72 | 12,147,428 |
| Development | 12 | 1,920,947 |
| Test | 12 | 2,270,411 |
| Total | 96 | 16,338,786 |

Total frames, including invalid frames: 16,984,571.

## 3. Available features

| Feature | Dimensions per frame |
|---|---:|
| Log-Mel | 80 |
| Original four-pair IPD | 512 |
| All-pair IPD | 3584 |
| Pyannote intermediate features | 128 |

All features use the common AMI 10 ms frame grid.

The all-pair IPD features contain cosine and sine components
for 28 microphone pairs and 64 selected FFT bins.

## 4. Pyannote feature regeneration

The previously extracted Pyannote features were unavailable
locally and were regenerated using the original extraction
algorithm and existing local model checkpoint.

### Software environment

- Python: 3.11.9
- PyTorch: 2.8.0
- TorchAudio: 2.8.0
- Pyannote.audio: 3.4.0
- Model: pyannote/segmentation-3.0
- Device: CPU

### Extraction configuration

- Input: Array1 microphone 01
- Sampling rate: 16 kHz
- Chunk duration: 10 seconds
- Chunk hop: 5 seconds
- Feature layer: classifier input
- Feature dimension: 128
- Alignment: linear interpolation to the AMI frame grid
- Chunk aggregation: equal averaging
- Output data type: float32

The extraction script was extended to accept configurable
AMI, output and checkpoint paths.

The original feature extraction algorithm was unchanged.

### Extraction results

- Meetings regenerated: 96
- Feature files: 96
- Total feature storage: approximately 8.10 GiB

## 5. Normalization consistency

The regenerated Pyannote training statistics were calculated
using valid frames from the 72 training meetings.

The original statistics were preserved and compared against
the regenerated statistics.

| Metric | Result |
|---|---:|
| Original valid training frames | 12,147,428 |
| Regenerated valid training frames | 12,147,428 |
| Training meeting sets identical | Yes |
| Mean vectors exactly equal | Yes |
| Standard deviation vectors exactly equal | Yes |
| Maximum absolute mean difference | 0.0 |
| Maximum absolute standard deviation difference | 0.0 |
| Mean RMSE | 0.0 |
| Standard deviation RMSE | 0.0 |

The original normalization statistics are retained.

Identical aggregate statistics provide evidence of
reproducibility but do not establish element-wise equality
with the unavailable original feature arrays.

## 6. Multimodal alignment audit

The alignment audit verified:

- Official dataset split membership.
- Feature and label frame counts.
- Feature dimensions and data types.
- AMI frame timestamps.
- Feature metadata.
- Sampled feature finiteness.
- Sampled consistency with the original four-pair IPD features.
- Training normalization provenance.
- Valid frame totals.

Results:

| Split | Meetings | Status |
|---|---:|---|
| Training | 72 | PASS |
| Development | 12 | PASS |
| Test | 12 | PASS |
| Total | 96 | PASS |

All expected valid frame counts were reproduced exactly.

## 7. Local feature storage

The large feature arrays remain outside the Git repository.

| Feature set | Local directory | Size |
|---|---|---:|
| All-pair IPD | D:/DeepLearning_AMI/ipd_all_pairs_3584 | 226.77 GiB |
| Pyannote | D:/DeepLearning_AMI/m3_pyannote_128 | 8.10 GiB |
| Original M2 | D:/DeepLearning_AMI/m2_compact_592 | Existing |

The two newly prepared feature sets occupy approximately
234.87 GiB.

## 8. Audit reports

- [All-pair IPD audit](results/all_pairs_ipd_audit.csv)
- [Regenerated Pyannote audit](results/m3_pyannote_regenerated_audit.csv)
- [Multimodal alignment audit](results/all_pairs_alignment_audit.csv)

## 9. Next experimental stage

Implement the following model configurations:

- M2-A: Log-Mel + all-pair IPD + SpeechTCN.
- M4-A: Pyannote + all-pair IPD + SpeechTCN.
- M4-B: Separate acoustic and spatial feature projections.
- M4-C: Learnable gated acoustic-spatial fusion.

The original dataset splits, training protocol and evaluation
metrics will be retained for controlled comparison.

Feature preparation and alignment are complete. No model
performance improvement is claimed at this stage.
