# Reproducibility Guide

## 1. Scope

This guide documents the original and extended AMI
overlapped speech detection experiments.

The final comparison comprises ten configurations
and three random seeds per configuration.

Existing result files, checkpoints and transformation
artifacts should be preserved.

## 2. Software environments

The project uses Windows, Python and PowerShell.

The extended SpeechTCN experiments were performed
using CPU-based PyTorch.

Pyannote extraction uses a separate compatible Python
environment because its dependencies differ from the
main training environment.

Principal dependencies include:

- NumPy
- SciPy
- PyTorch
- Torchaudio
- Scikit-learn
- Matplotlib
- Pyannote.audio (feature extraction environment)

The original M1 experiment used a separate XPU
training configuration, documented in its experiment report.

Environment reconstruction must account for the original
hardware and library versions. Exact bitwise reproduction
across different software versions is not guaranteed.

## 3. Local data requirements

The experiments require access to the AMI corpus.

The following paths describe the original experimental
machine and may require adjustment for another installation.

| Data | Local path |
|---|---|
| AMI corpus | D:/amicorpus |
| Raw all-pair IPD | D:/DeepLearning_AMI/ipd_all_pairs_3584 |
| Original compact M2 features | D:/DeepLearning_AMI/m2_compact_592 |
| Log-Mel features | C:/DeepLearning_AMI/logmel_80 |
| Pyannote features | C:/DeepLearning_AMI/m3_pyannote_128 |
| Compressed IPD | C:/DeepLearning_AMI/ipd_pca_512 |
| PCA artifacts | C:/DeepLearning_AMI/pca_models |

Repository-relative local data locations include:

```
outputs/labels/
outputs/dataset_audit/official_es_is/
outputs/training/
outputs/evaluation/
```

The audit directory contains the original split manifests
and training-only normalization statistics needed by
the dataset implementations.

Generated arrays, checkpoints and local dependencies
are excluded from version control.

A fresh Git clone alone is not sufficient to execute
the complete data-dependent workflow.

## 4. Dataset validation

The expected partition is:

| Split | Meetings | Valid frames |
|---|---:|---:|
| Training | 72 | 12,147,428 |
| Development | 12 | 1,920,947 |
| Test | 12 | 2,270,411 |

The meeting partition, frame labels, acoustic features
and spatial features must satisfy the alignment checks
before training.

See:

- all_pairs_feature_readiness.md
- all_pairs_dataset.md
- all_pairs_ipd_extraction.md

## 5. Original model configurations

The original training procedures are documented in:

- m1_official_expanded_baseline_results.md
- m2_4pair64_official_results.md
- m3_pyannote_official_results.md
- m4_pyannote_ipd_official_results.md

The common evaluation implementation is:

```
scripts/evaluate_all_models_official.py
```

For a fresh evaluation, using the original checkpoints
and required local feature paths:

```powershell
python -m scripts.evaluate_all_models_official --split development

python -m scripts.evaluate_all_models_official --split test --confirm-test
```

Use a separate output directory if evaluation results
already exist. Test evaluation must not be used for
checkpoint selection or threshold optimization.

## 6. All-pair IPD extraction

Connect the drive containing the AMI corpus and ensure
sufficient free storage.

```powershell
python -m scripts.batch_extract_ipd_all_pairs --ami-root "D:\amicorpus" --output-dir "D:\DeepLearning_AMI\ipd_all_pairs_3584"
```

The uncompressed all-pair IPD features contain 3,584
dimensions and occupy approximately 226.77 GiB.

The preliminary uncompressed M2-A experiments are
documented separately and are not included among the
30 completed comparative training runs.

Pyannote feature extraction and normalization validation
are documented in all_pairs_feature_readiness.md.

## 7. PCA fitting

Randomized PCA is fitted using 100,000 valid frames
sampled proportionally across training meetings.

```powershell
python -m scripts.fit_ipd_pca --cpu-threads 4
```

For an existing PCA model:

```powershell
python -m scripts.fit_ipd_pca --verify-only
```

The original fit uses seed 42, 512 components,
float32 representations and no whitening.

The fitting sample contains training meetings only.

Reference model SHA256:

```
62de3f3780c40017e5e62903028cf2e909e6977eefe37f15a67a918e36baf7fa
```

Re-fitting in a different environment may produce
numerically different artifacts.

## 8. PCA transformation

```powershell
python -m scripts.transform_ipd_pca --chunk-frames 2048 --cpu-threads 4
```

The transformation preserves meeting frame order
and produces 512-dimensional features.

Existing artifacts can be checked using:

```powershell
python -m scripts.transform_ipd_pca --verify-only
```

The original transformed feature collection contains
96 meetings and occupies approximately 32.396 GiB.

The source all-pair IPD drive may be required for
transformation and integrity checks.

## 9. Log-Mel feature preparation

The original 80-dimensional Log-Mel features are
recovered from the verified compact M2 feature arrays.

```powershell
python -m scripts.prepare_m2_pca_logmel
```

The resulting arrays are stored under:

```
C:/DeepLearning_AMI/logmel_80
```

The original training-only normalization statistics
are reused.

## 10. PCA fusion model training

The following commands describe fresh training runs.
Existing completed runs must not be overwritten.

### Log-Mel-based configurations

```powershell
foreach ($model in @("m2pca", "m2b", "m2c")) {
    foreach ($seed in @(42, 43, 44)) {
        python -m scripts.train_m2_pca --model $model --seed $seed

        if ($LASTEXITCODE -ne 0) {
            throw "Training failed: $model seed $seed"
        }
    }
}
```

### Pyannote-based configurations

```powershell
foreach ($model in @("m4pca", "m4b", "m4c")) {
    foreach ($seed in @(42, 43, 44)) {
        python -m scripts.train_pca_fusion --model $model --seed $seed

        if ($LASTEXITCODE -ne 0) {
            throw "Training failed: $model seed $seed"
        }
    }
}
```

Both training implementations use the common
SpeechTCN backbone and original training protocol.

Smoke testing, benchmarking and alternative output
directories are available through the command-line
options. Output protection prevents accidental
replacement of existing experiments.

Use --help to inspect the available options.

## 11. Extended model evaluation

Verify checkpoint and dataset readiness before
evaluation.

```powershell
python -m scripts.evaluate_pca_fusion --split development --preflight
```

Development evaluation:

```powershell
python -m scripts.evaluate_pca_fusion --split development --batch-size 8 --cpu-threads 4 --verify-hashes --resume
```

Test evaluation:

```powershell
python -m scripts.evaluate_pca_fusion --split test --batch-size 8 --cpu-threads 4 --verify-hashes --resume --confirm-test
```

All 18 extended development checkpoints were verified
before test evaluation.

The final results are preserved under:

```
docs/results/final_extended_evaluation/
```

## 12. Adaptive fusion diagnostics

Development analysis:

```powershell
python -m scripts.analyze_fusion_gates --split development --batch-size 8 --cpu-threads 4 --verify-hashes --resume
```

Test analysis:

```powershell
python -m scripts.analyze_fusion_gates --split test --batch-size 8 --cpu-threads 4 --verify-hashes --resume --confirm-test
```

These analyses cover M2-C and M4-C for all three seeds.

Results are preserved under:

```
docs/results/fusion_gate_analysis/
```

The diagnostic outputs must not be interpreted as
causal feature-importance measurements.

## 13. Figure generation

To regenerate the figures without overwriting the
committed figure directory:

```powershell
$figureDir = "outputs/figure_reproduction_$(Get-Date -Format yyyyMMdd_HHmmss)"

python -m scripts.plot_final_results --output-dir $figureDir
```

The complete figure generation requires the saved
individual frame prediction scores for the six PCA
variants.

When these local prediction archives are unavailable,
generate the other eight figures using:

```powershell
$figureDir = "outputs/figure_reproduction_without_pr_$(Get-Date -Format yyyyMMdd_HHmmss)"

python -m scripts.plot_final_results --skip-pr --output-dir $figureDir
```

The original M1 development statistics are taken from
the committed report when a complete local evaluation
CSV is unavailable.

The figure manifest records the source file hashes,
plotting library versions and generated filenames.

Source file hashes refer to the local bytes.
Windows and Linux line-ending conversions can change
file hashes without changing the numerical content.

## 14. Regression testing

Activate the main training environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run the regression tests:

```powershell
python -m unittest discover -s tests -v
```

Tests should be completed successfully before merging
substantial changes into the main branch.

Some data-dependent operations additionally require
the local feature arrays and compatible environments.

## 15. Interpretation and reproducibility limits

The experimental results describe the evaluated
AMI partition and the selected model configurations.

The study does not independently isolate the effects
of microphone-pair coverage and PCA compression.

Statistical significance of small differences has
not been established.

The original test results were examined before the
extended experiments. The extended evaluation uses
the same test partition with no additional test-based
checkpoint selection or threshold optimization.

All diagnostic results are retained for transparency.


## 16. Recorded software environment

The installed package versions for the training,
evaluation and Pyannote extraction environments
are documented in:

[Software environment](software_environment.md)

The final regression test suite passed before
integration into the main branch.

