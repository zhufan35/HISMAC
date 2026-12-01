# HISMAC: A Hippocampus-Inspired Spiking Neural Network for Wearable Human Activity Recognition under Incomplete Sensing

## Project overview

HISMAC is a hybrid spiking–recurrent model for wearable human activity
recognition under synthetic sensor missingness. The release contains the
model implementation, PAMAP2 preprocessing code, five-seed training protocol,
evaluation utilities, the ten S4 model ablations, entropy-threshold selection,
Full/Entropy/Random selective-update experiments, and DG representation
analysis.

This repository does not distribute PAMAP2, model checkpoints, or result
tensors. Dataset access must follow the PAMAP2 provider's terms.

## Architecture

The default paper input is `[batch, 512, 39]`.

```text
sensor window (512 x 39)
  -> EC linear projection (64)
  -> coarse temporal branch: Conv1d(k=5, stride=4)  -> 128 steps
  -> fine temporal branch:   Conv1d(k=3, stride=2)  -> 256 steps
                              AvgPool1d(k=2)        -> 128 steps
  -> branch fusion
  -> DG LIF recurrence + 128-d sliding spike count
     + 32-d membrane projection                       -> 160 features
  -> CA3 GRU (128 hidden)
  -> CA1 base prediction + correction + gate + mode head
```

The final code retains the model computation used in the paper. See
[`docs/IMPLEMENTATION_DETAILS.md`](docs/IMPLEMENTATION_DETAILS.md).

## Repository structure

```text
configs/       Released training and experiment configurations
data/          PAMAP2 preprocessing implementation
models/        HISMAC and official ablation variants
training/      Training runner and YAML entry point
evaluation/    Pooled, per-subject, per-class and confusion metrics
experiments/   Main, ablation, entropy-sweep and selective-update drivers
analysis/      DG/EC representation geometry analysis
scripts/       Data preparation, synthetic-interface and smoke tests
docs/          Protocol and reproducibility documentation
```

## Requirements

The formal experiments used Python 3.6.13, PyTorch 1.10.2+cu113,
CUDA 11.3 and an RTX 2080 Ti.

```bash
conda env create -f environment.yml
conda activate hismac
```

or:

```bash
python -m pip install -r requirements.txt
```

## Dataset preparation

Download PAMAP2 from the official UCI Machine Learning Repository. Then place
the raw `Protocol/subject*.dat` files under:

```text
data/PAMAP2/PAMAP2_Dataset/
```

Generate the 39-channel PAMAP2-Hard-Context archive:

```bash
python scripts/prepare_data.py --config configs/main_experiment.yaml
```

The default output is:

```text
data/processed/pamap2_hard_context_39.npz
```

## Data preprocessing

- The split is subject-independent: train `{101,102,103,104,105,108}`,
  validation `{106}`, test `{107,109}`.
- Normalisation mean and standard deviation are fitted on training subjects
  only.
- Windows have length 512 and stride 128.
- Full/hand/chest/ankle conditions are sampled with probabilities
  `0.4/0.2/0.2/0.2`.
- Gaussian noise with standard deviation `0.03` is applied before masking.
- The selected IMU block is zeroed last.
- The paper's default is IMU-only 39 channels. The legacy 40-channel archive
  is not used by the released experiments.

## Training

Train one seed:

```bash
python training/train.py \
  --config configs/main_experiment.yaml \
  --seed 456 \
  --output-dir runs/main/seed_456
```

The released five seed identifiers are `456, 7, 2032, 1701, 101`.
Checkpoint selection uses validation Macro-F1. Main training uses AdamW,
learning rate `1e-3`, weight decay `1e-5`, batch size 32, 15 epochs, gradient
clipping 1.0, auxiliary-mode weight 0.1, spike-sparsity weight 0.001, and
CA1-signal-sparsity weight 0.01.

## Evaluation

```bash
python evaluation/evaluate.py \
  --config configs/main_experiment.yaml \
  --checkpoint runs/main/seed_456/best_model.pt \
  --split test
```

The evaluator writes pooled ACC, present-class Macro-F1, fixed-12 Macro-F1,
D-Acc, clean-condition accuracy, per-class metrics, per-subject metrics,
confusion matrix and predictions.

## Ablation studies

The ten S4 configurations are defined in
[`configs/ablation.yaml`](configs/ablation.yaml):

```bash
python experiments/run_ablation.py \
  --config configs/ablation.yaml \
  --seed 456
```

Full, no auxiliary loss and no spike regularizer are controlled training
settings. Coarse-only, fine-only, mean-pool CA3, rate-only DG, continuous DG,
CA1 Base-only and CA1 Ungated use their corresponding released implementations.

## Entropy-based selective updating

The entropy gate changes only whether the current batch performs backward and
optimizer update. Every batch still executes a forward pass. It is not an
inference accelerator.

Validation-only threshold sweep:

```bash
python experiments/run_entropy_sweep.py \
  --config configs/selective_updating.yaml
```

The script evaluates 13 thresholds from `0.00` to `0.48`, never computes test
metrics during selection, and records a selection lock.

Paired Full/Entropy/Random arms:

```bash
python experiments/run_selective_updates.py \
  --config configs/selective_updating.yaml
```

The random arm matches the per-seed entropy update ratio. The trainer records
actual optimizer-step counts and skipped batches.

The formal batch-level instrumentation used for update decisions, entropy
traces and paired update schedules is retained in
`training/selective_instrumented.py`. It calls the same released model and
training runner and requires no private paths.

## Smoke test

```bash
python scripts/smoke_test.py
```

The smoke test checks the `1 x 512 x 39` model interface, loss, backward,
optimizer step, all ten ablation configurations, both entropy-gate decisions,
the synthetic data interface and one end-to-end training step.

## Reproducibility

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and
[`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md). The large
experimental result package is intentionally not included in this repository.

## Citation

```bibtex
@misc{hismac2026,
  title  = {HISMAC: A Hippocampus-Inspired Spiking Neural Network for Wearable
            Human Activity Recognition under Incomplete Sensing},
  author = {{HISMAC authors}},
  year   = {2026},
  note   = {Manuscript and venue information to be updated}
}
```

## License

The HISMAC source code is released under the MIT License. Third-party datasets
and external baseline implementations are not included and remain governed by
their own licenses.

## Contact

For questions and reproducibility issues, open a GitHub issue in this
repository. Publication author contact details will be added before release.
