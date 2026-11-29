# M2: Four Microphone Pairs and 64 FFT Bins

## 1. Objective

Evaluate whether using four microphone pairs improves
frame-wise overlapped speech detection compared with
the previously completed two-pair, 64-bin M2 model.

Results are development-only; the held-out test set
was not evaluated.

## 2. Feature configuration

| Parameter | Value |
|---|---|
| Dataset | AMI ES/IS, official 72/12/12 split |
| Log-Mel | 80 features, microphone 01 |
| Microphone pairs | 01-05, 02-06, 03-07, 04-08 |
| FFT bins | 64 uniformly selected from 257 |
| IPD | cos(IPD), sin(IPD), -30 dB mask |
| IPD features | 4 × 64 × 2 = 512 |
| Total features | 592 |
| Frame hop | 10 ms |
| Model | SpeechTCN |
| Parameters | 161,667 |

Features were derived from the existing 2,136-feature
M2 arrays without repeating STFT or IPD extraction.
Compatibility with the earlier 336-feature arrays was
checked during conversion at sampled frame positions.

## 3. Training configuration

| Parameter | Value |
|---|---|
| Hardware | Laptop CPU |
| Seeds | 42, 43, 44 |
| Training meetings | 72 |
| Development meetings | 12 |
| Sequence length | 200 frames |
| Training stride | 100 frames |
| Development stride | 200 frames |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Maximum epochs | 20 |
| Early stopping patience | 5 |
| Loss | Unweighted masked cross-entropy |
| Checkpoint metric | Development overlap AP |

Only log-Mel features were normalized using
training-derived M1 normalization statistics.

## 4. Results

All results below correspond to the checkpoint
selected by maximum development overlap AP.

| Seed | Best epoch | Epochs run | Overlap AP | Precision | Recall | Overlap F1 | Macro-F1 | Dev loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 7 | 12 | 0.7024 | 0.7413 | 0.5800 | 0.6508 | 0.7919 | 0.2986 |
| 43 | 8 | 13 | 0.7086 | 0.8219 | 0.5030 | 0.6241 | 0.7830 | 0.3045 |
| 44 | 7 | 12 | 0.7064 | 0.8074 | 0.5153 | 0.6291 | 0.7798 | 0.3013 |

### Three-seed mean ± sample standard deviation

| Metric | Mean ± SD |
|---|---:|
| overlap_ap | 0.7058 ± 0.0031 |
| overlap_precision | 0.7902 ± 0.0430 |
| overlap_recall | 0.5328 ± 0.0414 |
| overlap_f1 | 0.6347 ± 0.0142 |
| macro_f1 | 0.7849 ± 0.0063 |
| dev_loss | 0.3014 ± 0.0030 |

## 5. Comparison with previous experiments

| Model | Dimensions | Mean overlap AP | Mean overlap F1 | Mean macro-F1 |
|---|---:|---:|---:|---:|
| M1 log-Mel | 80 | 0.5735 | 0.5187 | 0.7411 |
| M2, 2 pairs × 64 bins | 336 | 0.6661 | 0.6135 | 0.7757 |
| M2, 4 pairs × 64 bins | 592 | 0.7058 | 0.6347 | 0.7849 |

The M1 and M2-336 means come from the previously
documented official-split experiments.

Overlap AP difference vs M2-336: +0.0397.

This is a development-set comparison across three
training seeds, not a statistical significance test.
The models differ in parameter count, so improvement
cannot be attributed solely to the extra microphone pairs.

## 6. Reproducibility

Relevant implementation files:

- `scripts/convert_m2_2136_to_592.py`
- `scripts/train_m2_compact_592.py`
- `scripts/summarize_m2_4pair64.py`
- `src/models/tcn.py`
- `src/training/engine.py`
- `src/training/evaluation.py`

Large feature arrays and model checkpoints remain local
and must not be committed to Git.

Development checkpoint selection used overlap AP.
The held-out test partition remains reserved for final
evaluation after the experiment choices are finalized.

