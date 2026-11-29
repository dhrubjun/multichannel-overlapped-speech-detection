# M2: Two Microphone Pairs and 128 FFT Bins

## 1. Objective

Evaluate whether increasing frequency-bin resolution
from 64 to 128 bins improves overlapped speech detection
when using two microphone pairs.

Compare this configuration with four microphone pairs
and 64 bins at equal input dimensionality.

Only development results are reported here.
The held-out test split was not evaluated.

## 2. Feature configuration

| Parameter | Value |
|---|---|
| Dataset | AMI ES/IS, 72/12/12 split |
| Log-Mel | 80, microphone 01 |
| Microphone pairs | 01-05, 02-06 |
| FFT bins per pair | 128 selected from 257 |
| IPD representation | cos(IPD), sin(IPD) |
| IPD energy mask | -30 dB |
| Spatial features | 2 × 128 × 2 = 512 |
| Total features | 592 |
| Frame hop | 10 ms |
| Architecture | SpeechTCN |
| Parameters | 161,667 |

The selected features were extracted from existing
2,136-dimensional M2 arrays. No new audio
preprocessing or STFT extraction was required.

## 3. Training protocol

| Parameter | Value |
|---|---|
| Training meetings | 72 |
| Development meetings | 12 |
| Test meetings | 12, unused |
| Seeds | 42, 43, 44 |
| Device | CPU |
| Sequence length | 200 frames |
| Training stride | 100 frames |
| Development stride | 200 frames |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Maximum epochs | 20 |
| Early stopping patience | 5 |
| Loss | Masked unweighted cross-entropy |
| Checkpoint selection | Pooled development overlap AP |

Log-Mel features were normalized using the
training-only M1 normalization statistics.

## 4. Three-seed results

Metrics are taken from the epoch selected by
maximum pooled development overlap AP.

| Seed | Best epoch | Epochs run | Overlap AP | Precision | Recall | Overlap F1 | Macro-F1 | Dev loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 9 | 14 | 0.6795 | 0.7563 | 0.5311 | 0.6240 | 0.7784 | 0.3075 |
| 43 | 9 | 14 | 0.6797 | 0.7356 | 0.5589 | 0.6352 | 0.7760 | 0.3170 |
| 44 | 14 | 19 | 0.6796 | 0.7323 | 0.5544 | 0.6311 | 0.7823 | 0.3172 |

### Mean and sample standard deviation

| Metric | Mean ± SD |
|---|---:|
| overlap_ap | 0.6796 ± 0.0001 |
| overlap_precision | 0.7414 ± 0.0130 |
| overlap_recall | 0.5481 ± 0.0149 |
| overlap_f1 | 0.6301 ± 0.0056 |
| macro_f1 | 0.7789 ± 0.0032 |
| dev_loss | 0.3139 ± 0.0055 |

## 5. Comparison with earlier experiments

| Model | Features | Parameters | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| M1 log-Mel | 80 | 128,899 | 0.5735 | 0.5187 | 0.7411 |
| M2: 2 pairs × 64 bins | 336 | 145,283 | 0.6661 | 0.6135 | 0.7757 |
| M2: 2 pairs × 128 bins | 592 | 161,667 | 0.6796 | 0.6301 | 0.7789 |
| M2: 4 pairs × 64 bins | 592 | 161,667 | 0.7058 | 0.6347 | 0.7849 |

Previous model means are from the corresponding
official-split three-seed experiment reports.

AP improvement over 2 pairs × 64 bins: +0.0135.

AP difference relative to 4 pairs × 64 bins: -0.0262.

The two 592-feature models have equal parameter
counts but different microphone and frequency
selections. Results suggest that the four-pair
configuration performs better in this setting.

These development results are descriptive.
No statistical significance test was performed.

## 6. Reproducibility

Implementation files:

- `scripts/convert_m2_2136_to_2pair128.py`
- `scripts/train_m2_2pair128.py`
- `scripts/summarize_m2_2pair128.py`
- `run_m2_2pair128_all_seeds.ps1`

Large feature arrays and checkpoints remain local.
They are excluded from the Git repository.

The held-out test data will be used only for
final evaluation after model selection.
