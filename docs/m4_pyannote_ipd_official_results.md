# M4: Frozen Pyannote + IPD + SpeechTCN

## Objective

Evaluate whether spatial IPD features improve overlap detection when added to frozen pretrained Pyannote representations. Results in this report are **development-set results**, not held-out test results.

## Configuration

- AMI ES/IS split: 72 train, 12 development, 12 test meetings. Test not used for model selection.
- Features: 128 pretrained Pyannote classifier-input dimensions + 512 IPD dimensions (4 microphone pairs × 64 FFT bins × cos/sin), 640 dimensions total.
- IPD reused from existing M2 592-dimensional arrays, columns 80:592. Pyannote reused from M3 128-dimensional feature arrays. Constructed dynamically per training window.
- Pyannote features standardized with train-only statistics from 12,147,428 valid training frames; IPD scaling unchanged from M2.
- SpeechTCN: 164,739 trainable parameters; sequence length 200, train stride 100, development stride 200.
- AdamW LR=0.001, weight decay=0.0001; batch 8; maximum 20 epochs; early stopping patience 5; unweighted masked cross-entropy.
- Best checkpoints selected on pooled development overlap average precision; seeds 42, 43, 44.

## Development metrics at AP-selected checkpoints

| Seed | Best epoch | Epochs completed | Overlap AP | Precision | Recall | Overlap F1 | Macro-F1 | Dev loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 7 | 12 | 0.7592 | 0.7554 | 0.6128 | 0.6767 | 0.8223 | 0.2463 |
| 43 | 6 | 11 | 0.7595 | 0.7426 | 0.6274 | 0.6801 | 0.8235 | 0.2427 |
| 44 | 9 | 14 | 0.7611 | 0.7270 | 0.6461 | 0.6842 | 0.8247 | 0.2495 |

### Three-seed means and sample standard deviations

| Metric | Mean ± SD |
|---|---:|
| overlap_ap | 0.7599 ± 0.0010 |
| overlap_precision | 0.7417 ± 0.0142 |
| overlap_recall | 0.6288 ± 0.0167 |
| overlap_f1 | 0.6803 ± 0.0038 |
| macro_f1 | 0.8235 ± 0.0012 |
| dev_loss | 0.2462 ± 0.0034 |

## Comparison with M3 development results

| Metric | M3 mean | M4 mean | M4 − M3 |
|---|---:|---:|---:|
| overlap_ap | 0.7575 | 0.7599 | +0.0024 |
| overlap_f1 | 0.6723 | 0.6803 | +0.0080 |
| macro_f1 | 0.8205 | 0.8235 | +0.0030 |
| overlap_precision | 0.7627 | 0.7417 | -0.0210 |
| overlap_recall | 0.6013 | 0.6288 | +0.0274 |

M4 gives a small descriptive AP and F1 improvement over M3, increasing recall while reducing precision. Results are not a formal significance test.

## Limitations and next steps

- Pyannote Segmentation 3.0 may have been pretrained on some AMI recordings used in this experiment; pretraining overlap has not been ruled out.
- Development scores are used for checkpoint selection; avoid tuning on test outcomes.
- Only three seeds are included. Differences are modest; evaluate recording-level variation before interpreting the gain.
- A final held-out test evaluation should follow development-based model selection, with consistent scoring across M1–M4.
- Outputs checked: each run’s configuration, history, and summary; best epoch exactly matches maximum development overlap AP.
