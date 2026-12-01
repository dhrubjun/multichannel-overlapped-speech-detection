# Final held-out AMI test evaluation: M1–M4

## Protocol

- Dataset: 96 AMI ES/IS meetings split into 72 train, 12 development, and 12 held-out test meetings.
- Test evaluation: 12 held-out meetings, 2,270,411 valid frames per seed/model.
- Models: M1 (80 log-Mel), M2 (80 log-Mel + 512 IPD), M3 (128 Pyannote), M4 (128 Pyannote + 512 IPD).
- Checkpoints: seeds 42, 43, 44; each selected solely by highest pooled development overlap AP.
- Evaluation: nonoverlapping 200-frame windows, identical valid-label masks, three-class argmax predictions.
- Overlap AP: calculated from pooled class-2 probabilities over all valid test frames; it is **not** a mean of per-meeting AP values.
- Overlap F1 and macro-F1: calculated from the pooled 3 × 3 confusion matrix for each seed.
- Reported variability: mean ± sample standard deviation over three seeds, not a confidence interval over meetings.
- The test set was not used for model selection or hyperparameter tuning.

## Main results

| Model | Overlap AP (mean ± SD) | Overlap F1 (mean ± SD) | Macro-F1 (mean ± SD) |
|---|---:|---:|---:|
| M1 | 0.5482 ± 0.0311 | 0.4462 ± 0.0462 | 0.7152 ± 0.0178 |
| M2 | 0.6883 ± 0.0059 | 0.5966 ± 0.0209 | 0.7722 ± 0.0092 |
| M3 | 0.7677 ± 0.0002 | 0.6805 ± 0.0042 | 0.8225 ± 0.0022 |
| M4 | 0.7665 ± 0.0025 | 0.6896 ± 0.0053 | 0.8257 ± 0.0017 |

Highest AP: **M3**. Highest overlap F1: **M4**. Highest macro-F1: **M4**.

## Paired model comparisons

- M2 versus M1: Δ pooled AP = +0.1401 (absolute), evaluated with the same test meetings.
- M4 versus M3: Δ pooled AP = -0.0012 (absolute).
- M4 versus M3: Δ overlap F1 = +0.0091 (absolute).
- These are descriptive differences across three seeds, not proof of statistical significance.

## Meeting-level diagnostics

Per-meeting overlap AP and F1 for every seed are included in `docs/results/final_test_per_meeting.csv`.
Review the ES2014a meeting separately because its reported AP is low across several configurations.
Do not use these test diagnostics to retune and reselect models against the same held-out split.

## Limitations

- Frozen Pyannote Segmentation 3.0 may have seen AMI audio during pretraining; the test split was held out from the course-project TCN training, not necessarily from backbone pretraining.
- The AMI test meetings are clustered within recording sessions. Frames are correlated, and three seeds alone do not characterize meeting-level uncertainty.
- An AP difference close to zero does not establish a generalizable advantage.

## Reproduction and data provenance

The report was derived from `outputs/evaluation/final_models/test/{seed_summary.csv,per_meeting.csv,evaluation_config.json}`.
The raw AMI recordings, feature files, and model checkpoints are intentionally not committed to Git.
