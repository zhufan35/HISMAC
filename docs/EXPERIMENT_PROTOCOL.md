# Experiment protocol

## Subject-independent split

| Split | Subjects | Windows |
|---|---|---:|
| Train | 101, 102, 103, 104, 105, 108 | 11,130 |
| Validation | 106 | 1,914 |
| Test | 107, 109 | 1,826 |

Subject 107 contributes 1,780 test windows and 11 classes. Subject 109
contributes 46 windows and one class. Per-subject values are reported
separately from pooled test metrics.

## Fixed seeds

The paper uses the five fixed identifiers:

```text
456, 7, 2032, 1701, 101
```

These were selected from an earlier 20-run audit. They are a fixed descriptive
comparison set, not an unbiased random-seed estimate.

## Main training recipe

- Optimizer: AdamW
- Learning rate: `1e-3`
- Weight decay: `1e-5`
- Batch size: 32
- Epochs: 15
- Gradient clipping: 1.0
- Scheduler: none
- Selection: highest validation fixed-12 Macro-F1

## S4 ablations

The ten configurations in `configs/ablation.yaml` correspond to:

1. Full HISMAC
2. Coarse-only EC
3. Fine-only EC
4. No auxiliary degradation loss
5. No spike-sparsity regularizer
6. Rate-only DG readout
7. Continuous leaky DG control
8. Mean-pool CA3
9. CA1 Base-only
10. CA1 Ungated correction

The continuous-DG control also disables the spike regularizer, because its
output is not a firing rate.

## S5 and S6 boundaries

S5 is a validation-only threshold sweep. The 13 candidate thresholds are:

```text
0.00, 0.04, 0.08, ..., 0.48
```

S6 is a separate paired experiment with Full, entropy-gated and random-update
arms. The independent S6 Full mean is not the same run family as the main-table
HISMAC mean.
