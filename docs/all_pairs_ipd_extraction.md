# All-Pair IPD Feature Extraction

## 1. Objective

Extend the spatial feature representation used in M2 and M4
from four microphone pairs to all 28 unique microphone pairs
of the eight-channel AMI microphone array.

The objective is to investigate whether additional spatial
information and improved feature fusion can improve
overlapped speech detection.

## 2. Dataset

The existing AMI ES/IS dataset partition is preserved.

| Partition | Meetings |
|---|---:|
| Training | 72 |
| Development | 12 |
| Test | 12 |
| Total | 96 |

Existing frame labels, timestamps and valid-frame masks
are retained without modification.

## 3. Extraction Configuration

| Parameter | Value |
|---|---|
| Microphone array | Array 1 |
| Microphone channels | 8 |
| Sampling frequency | 16000 Hz |
| Analysis window | 400 samples (25 ms) |
| Hop length | 160 samples (10 ms) |
| FFT size | 512 |
| Available frequency bins | 257 |
| Selected frequency bins | 64 |
| Microphone pairs | 28 |
| Mask threshold | -30 dB |
| IPD components | Cosine and sine |
| Feature dimension | 3584 |
| Data type | Float32 |
| Default chunk size | 1000 frames |

All unique microphone pairs are generated using combinations
of the eight microphone channels.

Frequency bins are selected using:

    np.linspace(0, 256, 64, dtype=np.int64)

Frequency-bin selection is performed after the original
energy masking operation.

The feature dimension is:

    28 pairs x 64 bins x 2 components = 3584

The flattened feature ordering is:

    microphone pair -> frequency bin -> component

## 4. Extraction Implementation

The extraction pipeline reuses the existing IPD implementation
in src/features/ipd.py.

Audio is read in chunks to limit memory consumption.
The extracted features are written directly to memory-mapped
NumPy arrays.

Each meeting produces:

    <meeting>_ipd_3584.npy
    <meeting>_ipd_3584.json

The JSON metadata records the extraction parameters,
feature dimensions, microphone pairs, selected frequency
bins and legacy compatibility status.

Incomplete extractions are identified using temporary
partial NumPy files.

## 5. Backward Compatibility

The original four microphone pairs are:

- Microphones 01 and 05
- Microphones 02 and 06
- Microphones 03 and 07
- Microphones 04 and 08

These pairs are included in the new 28-pair representation.

Their corresponding 512 IPD features are compared against
the original M2 compact feature arrays using:

    Relative tolerance: 1e-6
    Absolute tolerance: 1e-6

This verifies numerical compatibility with the original
spatial feature representation.

## 6. Validation

The extraction and batch validation scripts check:

- Audio sampling frequency and PCM format.
- Equal microphone recording lengths.
- Audio and label frame counts.
- Frame timestamp alignment during extraction.
- Expected feature dimensions.
- Float32 data type.
- Absence of NaN and infinite values.
- Expected IPD value range.
- Extraction metadata consistency.
- Complete meeting extraction.
- Unique meeting identifiers.
- Dataset partition sizes.
- Legacy four-pair compatibility when available.

## 7. Final Audit Results

Extraction and validation completed on 19 December 2026.

| Metric | Result |
|---|---:|
| Meetings extracted | 96 |
| Meetings validated | 96 |
| Failed meetings in final audit | 0 |
| Legacy compatibility passed | 96 |
| Validation success rate | 100% |
| Feature dimension | 3584 |
| Approximate storage | 226.77 GiB |

Intermediate extraction runs contained failed entries.
The final complete validation report confirms that all
96 meetings subsequently passed.

The final per-meeting audit report is available at:

[All-pair IPD audit](results/all_pairs_ipd_audit.csv)

## 8. Reproduction

Extraction scripts:

- scripts/extract_ipd_all_pairs.py
- scripts/batch_extract_ipd_all_pairs.py

Run the batch extraction from the repository root:

    python -m scripts.batch_extract_ipd_all_pairs --ami-root "D:\amicorpus" --output-dir "D:\DeepLearning_AMI\ipd_all_pairs_3584"

The output directory must exist before execution.

The official meeting split files and frame labels must
already be available.

The legacy M2 directory is currently configured inside
the extraction script.

Existing complete feature files are validated rather than
extracted again.

## 9. Storage and Version Control

The generated feature arrays are stored locally at:

    D:\DeepLearning_AMI\ipd_all_pairs_3584

Generated NumPy arrays and raw AMI recordings are not
committed to GitHub.

Only source code, methodology, audit summaries and
reproducibility instructions are version controlled.

## 10. Next Stage

The extracted IPD features will be combined dynamically
with existing Log-Mel and Pyannote features during training.

The initial experiments will preserve the existing SpeechTCN
architecture, dataset partitions, evaluation protocol and
random seeds.

Subsequent experiments will investigate separate acoustic
and spatial projections and learnable feature fusion.

No performance improvement is claimed at this stage.
