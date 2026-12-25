# PCA Fusion Training Pipeline

## Implementation

- scripts/pca_fusion_dataset.py
- src/models/fusion_tcn.py
- scripts/train_pca_fusion.py

## Execution modes

Smoke test:

    python -m scripts.train_pca_fusion --model m4pca --smoke

Benchmark:

    python -m scripts.train_pca_fusion --model m4pca --benchmark

Full training:

    python -m scripts.train_pca_fusion --model m4pca --seed 42

Supported models: m4pca, m4b and m4c.

Supported experiment seeds: 42, 43 and 44.

## Reproducibility

The trainer uses the official dataset partitions and a
dedicated seeded DataLoader generator to maintain consistent
training-window ordering across architectures.

PCA and normalization provenance are recorded through SHA256
hashes in the experiment configuration.

## Checkpoint protection

Existing experiment directories cannot be overwritten.

The best checkpoint is selected using development overlap AP.
Checkpoints and epoch histories are saved atomically.

Interrupted experiments must be preserved separately before
restarting. Exact training resumption is not implemented.

## Runtime measurement

Synchronous data-loading time is measured separately from
remaining training and evaluation processing time.

## Results

See pca_fusion_three_seed_results.md for the completed
nine-experiment development evaluation.
