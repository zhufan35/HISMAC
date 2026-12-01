# HISMAC code release audit

Audit date: 2026-12-01

## Source selection

The release was built from the formal 39-channel experiment tree on the GPU
server and from the final CA1 handoff package. Files were selected from run
metadata, final manifests and checkpoint-loading code rather than by filename
alone.

| Module | Released file | Source | Experiment | Public |
|---|---|---|---|---|
| Model | `models/hismac.py` | final `HippoModel_patched.py` (SHA-256 `00cf51a6a7ed49a0ed14551d2d2fa65c7a7adcdfdbc5e8fbd81e701441860c21`) | Main, S3, S5, S6, S7 | Yes |
| Training | `training/runner.py` | final `run_hippo_full_metrics.py` (SHA-256 `cd5ff4ed9eb64526da0f98e3f739ca41050f6ff9e2d82c874138d08ea2296aca`) | Main, S5, S6 | Yes |
| Data | `data/prepare_pamap2.py` | final `dataset/fix_pamapa2_data.py` (SHA-256 `1b85c30875e0da29a307d76334f3207d625c7d055504ef3386007a77fce8ee0d`) | S1 and all training | Yes |
| 39-channel conversion | `data/README.md`; direct 39-channel defaults in preprocessing | final 40-to-39 code `make_39ch.py` (SHA-256 `f13fd822a2a80b8023de2f0a5671995f3f076990398dbc279a78d48526a70260`) | S1 and Main | Yes |
| Evaluation | `evaluation/evaluate.py`, `evaluation/metrics.py` | final `eval_frozen.py`, `subject_audit.py`, and runner metric functions | S3 | Yes |
| Coarse/fine/CA3 ablations | `models/variants/*.py` | final STEP160 model files and `step160_model_common.py` | S4 | Yes |
| Rate-only DG | `models/variants/rate_only.py` | final `HippoModel_rate_only.py` (SHA-256 `3d2406288c92804ae0ddaf257b8afe70d5c33c0255a42fa0f45fad4f8dfa58e4`) | S4 | Yes |
| Continuous DG | `models/variants/continuous_dg.py` | final `HippoModel_c0.py` (SHA-256 `d392407a8881aadf41a78216f39d58a7440fc4721f426aa57b77a8a4cef04370`) | S4 | Yes |
| CA1 ablations | `models/ca1_ablation.py` | final `HippoModel_ca1_ablation.py` | S4 | Yes |
| Entropy gate / thresholds | `training/runner.py`, `experiments/run_entropy_sweep.py` | final runner plus STEP164/185 instrumentation behavior | S5 | Yes |
| Full/Entropy/Random | `experiments/run_selective_updates.py`; exact update instrumentation in `training/selective_instrumented.py` | final STEP186 run family and paired update logic | S6 | Yes |
| DG analysis | `analysis/dg_geometry.py` | final matched Full/A3 extraction logic | S7 | Yes |

## Included

- Exact HISMAC EC, DG, CA3 and CA1 computations.
- Final five-seed training parameters.
- 39-channel preprocessing and missing-sensor generation.
- Eleven activity classes plus degradation-mode supervision; 12 classification
  outputs including the twelve PAMAP2 activities.
- Ten S4 configurations.
- Validation-only 13-threshold entropy sweep.
- Full, entropy-gated and random selective-update policies.
- Pooled, per-subject, per-class and confusion-matrix evaluation.
- DG/EC representation and spike-feature extraction.
- Synthetic-data and smoke-test utilities.

## Deliberately excluded

- PAMAP2 raw data and processed datasets.
- Model checkpoints and prediction tensors.
- Experimental result tables and supplementary result archives.
- Server logs, private usernames, hostnames, IP addresses, SSH configuration
  and original project-server absolute paths.
- Historical, failed and tuning-only code.
- GRU, LSTM, Transformer, TinyHAR, SpikeDCL, DecomposeWHAR, RobustHAR,
  EmbraceNet and other baseline implementations whose release terms are not
  established in this package.
- The legacy 40-channel dataset.

## Modifications made for release

1. Renamed the main model file to `models/hismac.py`. Model equations, layer
   dimensions, spiking dynamics, CA3 recurrence and CA1 computation are
   unchanged.
2. Replaced garbled comments with English text. No executable expression was
   changed by comment cleanup.
3. Replaced absolute server paths in ablation imports with package-relative
   lookup.
4. Added missing output-directory creation before checkpoint saving.
5. Corrected optimizer-step bookkeeping so skipped batches are not counted as
   updates. The earlier runner counted every forward batch as an update.
6. Added explicit `full`, `entropy` and `random` update policies and prevented
   test evaluation during threshold sweeps.
7. Added a YAML configuration layer and CLI wrappers without altering tensor
   computations.
8. Changed PAMAP2 preprocessing defaults to the paper's 39-channel IMU-only
   setting. The legacy heart-rate channel remains explicitly selectable.
9. Consolidated subject-wise and fixed-12 Macro-F1 evaluation into the
    released evaluator.

## Verification environment

- Host selected for verification: private GPU server (address redacted)
- GPU: NVIDIA RTX 2080 Ti
- Python: 3.6.13
- PyTorch: 1.10.2+cu113
- CUDA: 11.3

## Verification completed

- All Python files pass `compileall`.
- Main model accepts `[1,512,39]`, produces 12-class logits and executes
  forward, loss, backward and one optimizer step.
- Registered parameter count is `156,637`, matching the paper.
- All ten S4 configurations instantiate and execute a forward pass.
- Entropy gate returns true under no-gate/full-update mode and false when the
  threshold is set above the observed entropy.
- Synthetic NPZ data passes through Dataset/DataLoader and the end-to-end
  training runner.
- The YAML training CLI and standalone evaluation CLI both run on GPU.
- Ablation and threshold/selective experiment drivers pass dry-run parsing.
- `SHA256SUMS.txt` validates every released source/document file after extracting
  the ZIP on Linux.
- All shell entry points pass `bash -n`.
- The ZIP root contains exactly `HISMAC_GitHub_Release/` and contains no
  datasets, checkpoints, logs, caches, or compiled Python files.

## Not verified in this release pass

- A complete five-seed retraining on real PAMAP2 was intentionally not run.
- Numerical reproduction of every published table is not claimed by this code
  audit alone.
- CUDA forward cost uses the paper's analytical proxy, not profiler-measured
  sparse hardware FLOPs.
- The GPU energy meter is optional and measures the whole GPU through NVML; it
  is not an edge-device or wall-plug energy measurement.

## Release-blocking items for the authors

- Confirm the MIT License and copyright holder.
- Replace `TO_BE_ADDED_AFTER_GITHUB_RELEASE` in `CITATION.cff`.
- Add the final manuscript citation/DOI after publication.
- Publish the GitHub repository and insert its URL into the paper's Code
  Availability statement.
