# Implementation details

## Tensor shapes

The model expects `[B, T, C]`. The formal PAMAP2 setting is
`[B, 512, 39]`.

1. EC linear projection: `[B,512,39] -> [B,512,64]`.
2. Coarse branch: `Conv1d(k=5, stride=4)` produces 128 time steps.
3. Fine branch: `Conv1d(k=3, stride=2)` produces 256 time steps, then
   `AvgPool1d(k=2)` produces 128 time steps.
4. The coarse branch plus projected fine branch form the EC-to-DG input.
5. DG emits a 128-dimensional sliding spike count and a projected 32-dimensional
   membrane trace, concatenated to 160 dimensions.
6. CA3 is a one-layer GRU with hidden size 128.
7. CA1 uses two hidden layers of width 96, a base classifier, a correction
   branch, a learned gate and a four-class degradation-mode head.

## DG dynamics

The membrane update is:

```text
v_t = v_{t-1} + dt * (-v_{t-1}/tau + I_t)
spike_t = SurrogateSpike(v_t, threshold_t)
v_t = v_t - spike_t * threshold_t
```

The default parameters are `tau=1.5`, `dt=0.05`, initial threshold `0.08`,
adaptive-threshold increment `0.02`, decay `0.95`, and a sliding spike-count
window of 8. The surrogate gradient is active for
`abs(v - threshold) < 0.3`.

## CA1 and losses

```text
logits = base_logits + gate * delta_logits
```

The full loss is:

```text
L = CE(activity)
    + 0.1 * CE(degradation mode)
    + 0.001 * mean DG spike rate
    + 0.01 * mean CA1 gate signal
```

Checkpoint selection uses validation fixed-12 Macro-F1.

## Entropy gate

For entropy-selective training, the CA1 predictive distribution is used:

```text
H(p) = -sum_c p_c log(p_c + epsilon)
update = H(p) > gamma
```

`gamma=0.16` was selected on validation subject 106. The test split was not
used for threshold selection.

When `update` is false, the training loop performs a forward pass and metric
collection but skips backward propagation, gradient clipping and the optimizer
step.
