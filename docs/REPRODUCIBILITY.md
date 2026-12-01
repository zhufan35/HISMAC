# Reproducibility

## Formal environment

- Python 3.6.13
- PyTorch 1.10.2+cu113
- CUDA 11.3
- cuDNN 8200
- NVIDIA RTX 2080 Ti

The code uses deterministic seeding for Python, NumPy and PyTorch, disables
cuDNN benchmarking and enables deterministic cuDNN overrides where available.

## Data identity

The 39-channel archive used for the final experiments has the logical keys:

```text
X_train, y_train, transition_train, subject_train
X_val, y_val, transition_val, subject_val
X_test, y_test, transition_test, subject_test
```

Additional sequence/activity arrays are retained by the preprocessing script.
No raw data or checkpoints are distributed.

## Commands

```bash
python scripts/smoke_test.py
python scripts/prepare_data.py --config configs/main_experiment.yaml
python training/train.py --config configs/main_experiment.yaml --seed 456
python evaluation/evaluate.py --config configs/main_experiment.yaml \
  --checkpoint runs/main/seed_456/best_model.pt
```

## Result-family boundaries

- Main HISMAC and S6 paired Full are different run families.
- S5 reports validation selection only.
- Mixed-missing test results and clean paired sensor-absence views are
  different evaluation protocols.
- Energy is an optional GPU NVML measurement and is not an edge-device energy
  claim.

## Release verification

`scripts/smoke_test.py` performs a CPU-compatible interface test. A CUDA
one-batch training run should also be performed on the target GPU before
tagging a release.
