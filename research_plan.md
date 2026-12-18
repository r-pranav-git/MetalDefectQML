# Research plan

**Direction A:** noise-aware, geometry-guided adaptive-depth quantum classifiers (see `docs/novelty_statement.md`). Frozen on 2026-12-17. Changes after this date are recorded in the change log at the bottom, with reasons.

Fairness and statistics rules are in `docs/experimental_protocol.md`.

## Research questions

| RQ | Question | Experiments |
|---|---|---|
| RQ1 | Does device-specific noise-aware depth selection improve classification robustness compared with noise-unaware adaptive-depth quantum classifiers? | 05, 06, 09 |
| RQ2 | Can EAMSC-BS geometric descriptors effectively guide per-image circuit-depth selection? | 05, 07 |
| RQ3 | Does combining noise-aware and geometry-guided routing improve classification performance per executed quantum gate? | 06–09 |
| RQ4 | Does the proposed quantum model provide benefits beyond a matched classical Fourier-feature surrogate? | 03, 04, 08, 09 |

## Experiment roadmap and status

Status values:
- **implemented**: the script exists and passes its unit tests on synthetic data.
- **validated**: the script has run on the real inputs and its checks passed.
- **pending**: not written yet. No placeholder scripts are created for pending experiments.

| # | Experiment | Purpose | Script (current name) | Status |
|---|---|---|---|---|
| 00 | Data validation | Split SHA-256, cache filename order and dimensions; reproduce the MetalDefectSSL test accuracies (SimCLR 92.71%, EAMSC-BS 92.71%, fusion 97.57%) | `experiments/00_data_validation.py` | validated (2026-12-17: 92.71 / 92.71 / 97.57% reproduced) |
| 01 | Pilot reproduction | Re-run the METALYX 2.0 4-qubit QNN (target 83.7 ± 2.8% on SimCLR + B-spline) | `experiments/01_pilot_reproduction.py` | validated (2026-12-17: all three within 2 SD of the pilot) |
| 02 | Compression analysis | Accuracy lost when compressing features to 2–32 values (classical only) | `experiments/02_compression_analysis.py` | validated (2026-12-17) |
| 03 | Classical and Fourier baselines | LR, SVM, Fourier-feature surrogate, parameter-matched MLPs (d = 1…4) and same-width bottleneck on identical compressed inputs (n = 4, 6, 8); full-feature reference | `experiments/03_classical_fourier_baselines.py` | validated (2026-12-17); re-run pending after the surrogate grid change |
| 04 | Fixed-depth VQC | Ring ansatz, depth d = 1…4 at n = 4, 6, 8 qubits, PCA-angle and learned-projection inputs; the noise-free reference for every routing method | `experiments/04_fixed_depth.py` | implemented |
| 05 | Garg-style adaptive depth | Gumbel-Softmax controller with a uniform per-layer penalty (noise-unaware); controller inputs compared: compressed features, SimCLR, EAMSC-BS; random routing; λ ∈ {0, 0.01, 0.05, 0.1, 0.2} | `experiments/05_garg_adaptive.py` | implemented |
| 06 | Noise-aware controller | Device-cost penalty from calibration data; controller sees the noise profile but no geometric features | — | pending |
| 07 | Geometry-guided controller | Controller conditioned on EAMSC-BS features; uniform penalty; depth-versus-geometry analysis | — | pending |
| 08 | Combined controller | Geometry and noise profile together (the proposed method) | — | pending |
| 09 | Noise evaluation | Depolarising sweeps and calibrated IBM noise models; accuracy–gate trade-off; optional small real-hardware run | — | pending |
| 10 | X-SDD locked evaluation | Final configuration frozen and hashed before the X-SDD test set is read; evaluated once | — | pending |

Scripts 00–02 were renamed to these roadmap names when experiment 03 was implemented. Results folders use the same names (for example `results/00_data_validation/`).

## Ablations for RQ1–RQ3 (experiments 05–08)

| Variant | Controller input | Depth cost | Answers |
|---|---|---|---|
| Fixed depth (04) | — | — | Baseline for all |
| Random routing | — | — | Is any learned routing useful? |
| Garg-style | compressed features | uniform λ·d | Reference noise-unaware method |
| Noise-only | noise profile | device cost | RQ1 |
| Geometry-only | EAMSC-BS | uniform λ·d | RQ2 |
| **Combined** | EAMSC-BS + noise profile | device cost | RQ3 |
| Combined, cost shuffled | EAMSC-BS + noise profile | device cost with the depth costs permuted | Checks that gains come from the correct cost |

Every variant is trained with seeds 0–4, at the same λ values, on the same compressed inputs, and evaluated on the same test images under the same noise models.

## Planned package reorganisation

Done together with the implementation of each component, never as empty folders:

| Planned module | Contents | Source today |
|---|---|---|
| `feature_extraction/` | Loading and validation of MetalDefectSSL features | `data.py` |
| `quantum_models/` | Circuits, fixed-depth VQC | `circuits.py`, `models.py` |
| `adaptive_controller/` | Garg-style, noise-aware and geometry-guided controllers | `models.AdaptiveDepthVQC` (Garg-style only) |
| `noise_models/` | Calibration-based device profiles, depth-cost computation, noisy simulators | `circuits.make_circuit(noise=...)` (depolarising only) |
| `classical_baselines/` | Matched MLP, LR/SVM, Fourier surrogate | `models.MatchedMLP` |

The data folder stays `data/` (not `datasets/`), because the loading code and `.gitignore` already use that path.

## Compute estimate

Measured on a laptop CPU (PennyLane 0.45.1 `default.qubit`, backprop, torch 2.16 CPU), with one training epoch over 1,151 samples at batch size 16:

| Model | Seconds per epoch |
|---|---:|
| Pilot: 4 qubits, StronglyEntanglingLayers × 3 | 9.4 |
| Ring ansatz: 6 qubits, fixed depth 4 | 6.9 |
| Adaptive: 6 qubits, D_max 4 (all depths simulated during training) | 19.1 |

These figures give:
- **Experiment 03:** about 15–20 minutes in total, all classical. Measured on full-size synthetic data: one representation at n = 8 with the 6,561-feature Fourier surrogate, LR, SVM, one matched MLP and one bottleneck network took 31 s.
- **Experiment 04:** 120 runs (3 qubit counts × 4 depths × 2 encodings × 5 seeds), measured at up to about 3 minutes per run (8 qubits, depth 4), so roughly 3–4 hours in total; about 1–1.5 hours for 6 qubits only. The script is resumable.
- **Experiment 01:** about 1 hour (25 epochs, 3 representations × 5 seeds).
- **Experiment 05:** 80 runs (3 controllers × 5 λ × 5 seeds, plus random routing × 5 seeds) at about 0.9 minutes each with the exact torch simulator, so about 75 minutes in total.
- **One adaptive variant with PennyLane:** about 40 minutes (5 seeds). The torch simulator (`fastsim.py`) cuts this about eightfold.
- **Noisy mixed-state simulation:** markedly slower. It needs measuring before experiment 09 is scheduled.

## Novelty checkpoints (must be complete before writing the paper)

See `docs/novelty_statement.md`, section 3. Until all five are done, documents use "proposed contribution", never "first".

## Change log

- 2026-12-17: Fourier surrogate regularisation grid extended from C ∈ {0.01, 0.1, 1, 10} to {0.001, 0.01, 0.1, 1, 10}.
  - **Reason:** in experiment 03 the n = 8 surrogate (6,560 features, 1,151 training images) scored below the n = 6 surrogate on both fusion and SimCLR inputs. C = 0.01, the strongest regularisation available, appeared insufficient.
  - **Timing:** decided after seeing experiment 03's classical results and before any Direction A quantum result. C is still chosen on validation macro-F1 only.
  - **Consequence:** experiment 03 is re-run, and both versions of its results are kept.

- 2026-12-17: initial plan (RQ1–RQ5: bottleneck, quantum versus classical, adaptive depth, fusion, noise) replaced by Direction A after the literature review (`docs/literature_review.md`). Reason: per-image adaptive depth is already published (Garg et al., 2026); the open gap is noise-conditioned, geometry-guided per-image routing.
- 2026-12-17: added `fastsim.RingSimulator`, an exact PyTorch state-vector simulator of the ring ansatz. It returns all depths in one pass and is used for noise-free adaptive-depth training (experiments 05–08).
  - **Reason:** PennyLane needed about 8 minutes per adaptive run; 80 runs would have taken more than 10 hours on a laptop.
  - **Validation:** values agree with PennyLane to within 1e-10 at every depth for 1–6 qubits, and gradients agree (`tests/test_fastsim.py`). Noisy simulation still uses PennyLane.
