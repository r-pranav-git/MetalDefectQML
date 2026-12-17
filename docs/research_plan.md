# Research plan

## Experiments

Run the experiments in order. Each script writes `results/<NN>_<name>/` containing `config.json`, the result CSVs, per-image predictions and a `run_log.json` (software versions, split hash, wall time).

| # | Script | Question | Main comparisons |
|---|---|---|---|
| 00 | `00_verify_inputs.py` | Are the inputs the frozen MetalDefectSSL split and features? | Split SHA-256, filename order, dimensions, and reproduction of the MetalDefectSSL full-feature logistic-regression accuracies (SimCLR 92.71%, EAMSC-BS 92.71%, fusion 97.57%) |
| 01 | `01_reproduce_pilot.py` | Does this code base reproduce the METALYX 2.0 4-qubit pilot? | 4 qubits, StronglyEntanglingLayers ×3, PCA-4, angle map [0, π], 25 epochs, batch 16, Adam lr 0.02, seeds 0–4. Target: B-spline + SimCLR fusion 83.7 ± 2.8%. Agreement within seed variation is expected; exact equality is not, because library versions differ. |
| 02 | `02_bottleneck.py` (RQ1) | How much does compression cost? | Classical LR/SVM on n ∈ {2, 4, 6, 8, 16, 32} PCA components and on learned projections, against full features |
| 03 | `03_fixed_depth_vqc.py` (RQ2) | Quantum versus classical on identical inputs | VQC with fixed depth d ∈ {1, 2, 3, 4} at n ∈ {4, 6, 8} qubits, against LR, SVM, a parameter-matched MLP and a same-width bottleneck |
| 04 | `04_adaptive_depth.py` (RQ3, RQ4) | Does adaptive depth help? | Adaptive model with λ ∈ {0, 0.01, 0.05, 0.1}; random routing; with and without classical fusion; best fixed-depth model from 03 |
| 05 | `05_noise_and_cost.py` (RQ5) | Robustness and cost | Depolarising noise p ∈ {0, 0.001, 0.01, 0.05} on the selected models; finite shots; training and inference time |
| 06 | `06_xsdd_locked.py` | Generalisation | Configuration frozen and hashed before the X-SDD test set is touched; evaluated once |

## Pre-specified primary comparisons

These are fixed here before any run. Holm correction is applied across them.

1. Best fixed-depth VQC versus the parameter-matched MLP on the same compressed input (RQ2).
2. Best fixed-depth VQC versus the RBF-SVM on the same compressed input (RQ2).
3. Adaptive model (selected λ) versus the best fixed-depth VQC (RQ3).
4. Adaptive model versus random routing (RQ3).
5. Hybrid (quantum + classical features) versus the classical features alone with the same classifier head (RQ4).

All other comparisons are secondary and reported as descriptive.

## Rules

- Model and hyperparameter selection uses validation macro-F1 only. The test partition is read once per final configuration.
- Every configuration is run with seeds 0–4 at minimum. Report mean ± SD across seeds, and per-seed McNemar tests against the comparator trained with the same seed.
- Compression (scalers, PCA, angle ranges) is fitted on the training partition only.
- "Parameter-matched" means equal trainable-parameter counts for the quantum head and the classical head, both counted from the input of the head (after compression) to the logits.
- Every result is saved whichever way it comes out, and every result is reported.

## Compute estimate

Measured on a laptop CPU (PennyLane 0.45.1 `default.qubit`, backprop, torch 2.16 CPU), with one training epoch over 1,151 samples at batch size 16:

| Model | Seconds per epoch |
|---|---:|
| Pilot: 4 qubits, StronglyEntanglingLayers × 3 | 9.4 |
| Ring ansatz: 6 qubits, fixed depth 4 | 6.9 |
| Adaptive: 6 qubits, D_max 4 (all depths simulated during training) | 19.1 |

At 25 epochs, experiment 01 (3 representations × 5 seeds) takes about 1 hour. One adaptive configuration (5 seeds) takes about 40 minutes. The noisy mixed-state simulator will be markedly slower; this needs measuring before experiment 05 is scheduled.

## Implementation notes

- **Adaptive depth in simulation.** During training, the circuit is evaluated at every depth 1…D_max and combined with a straight-through hard Gumbel-Softmax sample, so the loss gradient reaches the controller. This costs D_max circuit evaluations per sample in simulation. At inference, only the selected depth is executed. Resource claims therefore concern the executed circuit at inference (gate count and depth), not simulation time, and this must be stated.
- **Data re-uploading** is not used in the base design (one encoding layer), so the comparison with Garg et al. stays direct. It can be added as a secondary variant.
