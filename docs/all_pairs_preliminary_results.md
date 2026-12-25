# Preliminary All-Pair IPD Training Results

## Objective

Investigate whether using all 28 microphone pairs improves
overlapped speech detection compared with the original
four-pair IPD representation.

## Configuration

- Model: M2-A
- Architecture: SpeechTCN
- Log-Mel dimensions: 80
- IPD dimensions: 3584
- Total input dimensions: 3664
- Random seed: 42
- Training meetings: 72
- Development meetings: 12
- Batch size: 8
- Device: CPU

## Preliminary development results

| Epoch | Train loss | Dev loss | Overlap AP | Overlap F1 | Macro-F1 | Train min | Dev min |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.422373 | 0.330348 | 0.634311 | 0.593898 | 0.767175 | 181.28 | 7.28 |
| 2 | 0.372179 | 0.323143 | 0.653471 | 0.599225 | 0.765692 | 176.02 | 9.48 |

## Original M2 reference

Three-seed mean development results:

- Overlap AP: 0.7058
- Overlap F1: 0.6347
- Macro-F1: 0.7849

## Computational observations

- Original all-pair IPD storage: 226.77 GiB.
- Features stored on an external USB drive.
- Mean recorded epoch duration: 186.53 minutes.
- Total recorded runtime: 373.06 minutes.
- Random memory-mapped feature access is a suspected
  contributor to the computational bottleneck.

## Limitations

Only two completed epochs are available in the saved history.
These preliminary results cannot establish the converged
performance of M2-A.

No final test-set evaluation was performed for this experiment.

## Revised approach

1. Reduce all-pair IPD features from 3584 to 512 dimensions
   using training-only PCA.
2. Store compressed features on the internal NVMe SSD.
3. Evaluate direct concatenation using PCA-IPD.
4. Evaluate separate acoustic and spatial projections.
5. Evaluate adaptive gated fusion.
6. Compare development performance and computational cost.

The original all-pair features and checkpoints are retained.
