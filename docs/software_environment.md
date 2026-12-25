# Software Environment

## System

- Operating system: Windows 11
- Architecture: AMD64

## Python environments

| Package | Training and evaluation | Pyannote extraction |
|---|---|---|
| Python | 3.13.5 | 3.11.9 |
| numpy | 2.5.4 | 2.4.6 |
| scipy | 1.18.1 | 1.17.1 |
| scikit-learn | 1.9.1 | 1.9.1 |
| torch | 2.14.1+cpu | 2.8.0 |
| torchaudio | Not installed | 2.8.0 |
| matplotlib | 3.11.2 | 3.11.2 |
| threadpoolctl | 3.7.0 | 3.7.0 |
| soundfile | 0.14.0 | 0.14.0 |
| librosa | Not installed | Not installed |
| pyannote.audio | Not installed | 3.4.0 |
| huggingface-hub | Not installed | 0.36.2 |

## Execution configuration

- Extended experiments: CPU-based PyTorch.
- CPU threads: 4.
- Training batch size: 8.
- DataLoader workers: 0.
- Experimental seeds: 42, 43 and 44.
- PCA fitting seed: 42.
- Main training and Pyannote extraction environments are separate.

## Reproducibility limitations

These versions were recorded from the installed environments
during final project validation.
They are not a complete historical dependency lock.

Numerical reproducibility may depend on hardware,
library versions and floating-point implementations.

Original XPU-based experiments have separately documented
execution configurations.
