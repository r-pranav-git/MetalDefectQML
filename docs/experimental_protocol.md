# Experimental protocol

Fixed on 2026-12-17, before any Direction A experiment is run. Any later change must be recorded in the change log of `research_plan.md`, with its reason and with whether results had already been seen.

## 1. Data and partitions

- **NEU:** the frozen MetalDefectSSL split (seed 42; 1,151 train / 360 validation / 288 test; manifest SHA-256 `31aa935d6ccb2609…`). Experiment 00 must pass before any other experiment's results are used.
- **Features:** cached MetalDefectSSL features, unchanged: EAMSC-BS (51-D: B-spline 10, edge 7, multiscale curvature 24, geometry 10), SimCLR (512-D) and their concatenations.
- **X-SDD** is used only in experiment 10. Its configuration is frozen and hashed before its test images are read, and it is evaluated once.

## 2. Identical inputs and model selection

- Every compressor (scaler, PCA, angle range) is fitted on the NEU training partition only.
- When a quantum head is compared with a classical head, both receive **exactly the same compressed input vector** for each image.
- Model, hyperparameter, λ and epoch selection use validation macro-F1 only. The test partition is read once per final configuration.
- The MetalDefectSSL classical reference (full-feature logistic regression on EAMSC-BS + SimCLR, 97.57%) is reported in every results table, alongside the quantum results.

## 3. Baselines

| Baseline | Definition |
|---|---|
| Logistic regression, RBF-SVM | On the identical compressed input; C ∈ {0.1, 1, 10}, selected on validation |
| Parameter-matched MLP | n → h → 6 with tanh, h chosen so the trainable parameters equal those of the quantum head (circuit weights + readout), counted from the compressed input to the logits |
| Same-width bottleneck | Classical network forced through an n-unit layer, matching the qubit count |
| **Fourier-feature surrogate** | See section 4 |
| Fixed-depth VQC | d = 1…4, same ansatz and readout as the adaptive models |
| Random routing | Depth drawn uniformly per image; same circuit weights and training as the learned controllers |

## 4. Fourier-feature surrogate (RQ4)

With angle encoding RY(x_i) on qubit i and a single encoding layer (no data re-uploading), every Pauli-Z expectation of the circuit is a trigonometric polynomial in the encoded angles. Its frequencies lie in {−1, 0, 1}^n. It is therefore a linear combination of the 3^n basis functions

  φ_S(x) = ∏_i f_i(x_i),  f_i ∈ {1, cos x_i, sin x_i}.

The linear readout keeps the logits in the same span. The surrogate is a **regularised multinomial logistic regression on these 3^n features** (n = 4, 6, 8 gives 81, 729 and 6,561 features), with the regularisation strength selected on validation.

- **Why this is the right control:** the surrogate's function class contains every function the fixed-encoding circuit can represent, so it matches the accessible spectrum, not merely the parameter count. If the quantum model does not outperform it on identical inputs, any observed benefit cannot be attributed to quantum processing of the function.
- **If the encoding changes** (data re-uploading, different scaling), the spectrum changes, and the surrogate's basis is recomputed from the new spectrum (Schuld et al.; Landman et al., 2023). When 3^n is too large, random Fourier features drawn from that spectrum are used instead, and this is stated.

## 5. Noise models and device cost

**Noise settings**, fixed now:
- Noise-free state vector.
- Depolarising noise after every layer, p ∈ {0.001, 0.005, 0.01, 0.02}.
- Two calibrated noise models from IBM fake backends. They are chosen from those available in the installed Qiskit release before any results are seen, and their names and calibration dates are recorded in `results/09_*/config.json`.

**Device cost of depth d** (used by the noise-aware controllers):

  c(d) = − Σ_g n_g(d) · log(1 − ε_g) − Σ_q log(1 − r_q)

Here n_g(d) is the number of gates of type g in the circuit of depth d *after transpilation* to the target device's layout and native gates, ε_g is the calibrated error rate of gate type g, and r_q is the readout error of measured qubit q. c(d) is an estimate of −log(success probability).

**Noise profile** given to noise-aware controllers: the standardised vector [c(1), …, c(D_max), mean two-qubit error, mean one-qubit error, mean readout error].

**Training objective:** cross-entropy + λ · E_π[c(d)] for noise-aware controllers, and cross-entropy + λ · E_π[d] for noise-unaware (Garg-style) controllers.

## 6. Metrics

- **Primary:** test accuracy and macro-F1 under each noise setting; mean executed transpiled two-qubit gates and total gates per test image.
- **Accuracy–cost trade-off:** accuracy against mean executed gates across λ ∈ {0, 0.01, 0.05, 0.1, 0.2}, with the Pareto front reported. A ratio "accuracy per gate" may be quoted, but only alongside both raw values, since a ratio alone rewards trivially shallow circuits.
- **Robustness:** the accuracy drop from noise-free to each noise setting, for the same trained model.
- **Routing analysis (RQ2):** per-class distribution of chosen depths, and the association between chosen depth and each EAMSC-BS descriptor (permutation importance of the controller inputs; Spearman correlation of descriptor with depth).

## 7. Pre-specified primary comparisons

The rule for choosing the operating point is fixed now. For each routing variant, λ is chosen on validation as the value maximising validation macro-F1, subject to the mean executed two-qubit gate count being at most that of the fixed-depth d = 2 circuit (the **gate budget**). It is evaluated under the first calibrated noise model.

| # | Comparison | RQ |
|---|---|---|
| P1 | Combined (geometry + noise) vs Garg-style | RQ3 |
| P2 | Noise-only vs Garg-style | RQ1 |
| P3 | Geometry-only vs random routing | RQ2 |
| P4 | Combined vs best fixed depth within the gate budget | RQ3 |
| P5 | Best quantum model vs Fourier surrogate, identical inputs, noise-free | RQ4 |
| P6 | Best quantum model vs parameter-matched MLP, identical inputs, noise-free | RQ4 |

All other comparisons are secondary and reported descriptively.

## 8. Statistics

- **Seeds:** 0–4 for every configuration (model initialisation and data order). All five are reported.
- **Primary test:** each model's per-image correctness is averaged over the 5 seeds, and a paired sign-flip permutation test (10,000 permutations) is run on the per-image differences. Test images are the independent units. Holm correction is applied across P1–P6.
- **Secondary:**
  - per-seed exact McNemar tests against the comparator trained with the same seed
  - paired bootstrap 95% intervals on accuracy differences (5,000 resamples)
  - Wilson intervals on accuracies
- A non-significant result is reported as "no difference detected", not as equivalence.

## 9. Reporting

- Every configuration, seed and noise setting is saved and reported, including unfavourable results.
- Each result folder holds `config.json`, per-image predictions with chosen depths, training histories and `run_log.json` (software versions, split hash, wall time).
- All results are labelled as simulations, except any real-hardware run, which is labelled with the device name and date.
