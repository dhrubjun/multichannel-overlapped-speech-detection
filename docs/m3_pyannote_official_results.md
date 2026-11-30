# M3: Frozen Pyannote Features + SpeechTCN

## Objective and data

Evaluate 128-dimensional intermediate features from pretrained Pyannote Segmentation 3.0 (the input to its final classifier) as input to a three-class SpeechTCN. AMI ES/IS: 72 train, 12 development, 12 held-out test meetings. This report contains **development results only**.

## Feature extraction and training

- Audio: AMI microphone 01 at 16 kHz; frozen Pyannote Segmentation 3.0.
- Features: classifier-input vectors, 128 dimensions; 10-second chunks and 5-second hop; linear interpolation to 10 ms AMI frames and equal averaging across chunks.
- Normalization: featurewise mean and standard deviation estimated using 12,147,428 valid frames from training meetings only.
- Model: SpeechTCN, 131,971 parameters; 200-frame sequences; training stride 100 and development stride 200.
- AdamW (learning rate 0.001, weight decay 0.0001), batch size 8, maximum 20 epochs, early stopping patience 5.
- Unweighted masked cross-entropy; checkpoint selected by pooled development overlap AP; seeds 42, 43 and 44.

## Development results at AP-selected checkpoint

| Seed | Best epoch | Epochs run | Overlap AP | Precision | Recall | Overlap F1 | Macro-F1 | Dev loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 5 | 10 | 0.7586 | 0.7489 | 0.6145 | 0.6751 | 0.8215 | 0.2357 |
| 43 | 3 | 8 | 0.7558 | 0.7722 | 0.5923 | 0.6704 | 0.8203 | 0.2374 |
| 44 | 9 | 14 | 0.7582 | 0.7669 | 0.5972 | 0.6715 | 0.8197 | 0.2362 |

### Across-seed mean ± sample SD

| Metric | Mean ± SD |
|---|---:|
| overlap_ap | 0.7575 ± 0.0015 |
| overlap_precision | 0.7627 ± 0.0122 |
| overlap_recall | 0.6013 ± 0.0116 |
| overlap_f1 | 0.6723 ± 0.0024 |
| macro_f1 | 0.8205 ± 0.0009 |
| dev_loss | 0.2364 ± 0.0009 |

## Comparison with prior development experiments

| Model | Overlap AP | Overlap F1 | Macro-F1 |
|---|---:|---:|---:|
| M1 log-Mel + TCN | 0.5735 | 0.5187 | 0.7411 |
| M2 two pairs, 64 bins + TCN | 0.6661 | 0.6135 | 0.7757 |
| M2 two pairs, 128 bins + TCN | 0.6796 | 0.6301 | 0.7789 |
| M2 four pairs, 64 bins + TCN | 0.7058 | 0.6347 | 0.7849 |
| M3 Pyannote + TCN | 0.7575 | 0.6723 | 0.8205 |

M3 exceeds the highest previously observed M2 development overlap AP by approximately 0.0517. These are descriptive comparisons across configurations, not formal significance tests.

## Limitations and next steps

- The pretrained Pyannote model was trained using AMI data; overlap of its pretraining recordings with these splits is a possible source of contamination. The held-out meetings are unseen by this TCN training, but may not be unseen by the pretrained feature extractor.
- No held-out test metrics have been calculated or reported here.
- M4 will concatenate the same Pyannote features with IPD; select the final configurations using development data before evaluating the held-out test meetings.
- Uploaded source artifacts: per-seed config, history, summary, and checkpoint files. This report re-extracts all checkpoint metrics from the saved best epochs.
