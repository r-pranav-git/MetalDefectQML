# Novelty statement (proposed, not yet verified)

**Status:** candidate. Based on the 37-paper screening review in `literature_review.md`, which was mostly abstract-level. Use the wording "proposed contribution" until every checkpoint in section 3 is complete.

## 1. What is already published (not claimed)

- Hybrid CNN + variational-circuit classifiers for surface defects, including NEU (QSurfNet 2023; Bhowmik & Thapliyal 2024).
- Per-image adaptive circuit depth with a resource penalty (Garg et al., 2026), and an input-dependent depth predictor outside defect classification (arXiv:2508.07026).
- Noise-aware selection of circuit architecture and depth for a task or device (QuantumNAS; noise-aware variable-depth NSGA-II, *Phys. Rev. A* 2026).
- Depth-stratified intermediate measurements under IBM-calibration noise, fixed per model (Kim, Araujo & Park, arXiv:2602.21953).
- Prediction of noisy-device accuracy loss from transpiled depth and class relative entropy, per model and backend (Shinde et al., arXiv:2603.21300).
- Random-Fourier-feature dequantization of fixed variational circuits (Landman et al., 2023; Sweke et al., 2025).

## 2. Proposed contributions

> A variational quantum classifier whose circuit depth is selected **per input image** by a controller conditioned on **interpretable geometric descriptors** (EAMSC-BS) and on a **device noise profile**. It is trained against a **device-specific cost** derived from transpiled gate counts and calibration error rates. It is evaluated by the accuracy achieved for the quantum gates executed under calibrated noise, against noise-unaware adaptive routing, fixed depths, random routing, parameter-matched classical heads and a **matched classical Fourier-feature surrogate**.

| # | Proposed contribution | Gap it addresses (literature review section 4) | Nearest prior work and difference |
|---|---|---|---|
| C1 | Noise-aware per-image depth routing | G1 | Garg et al.: per image, noise-free. QuantumNAS and *PRA* 2026: noise-aware, per task. Kim, Shinde: noise-aware, fixed or diagnostic only |
| C2 | Geometry-guided routing with analysis of which descriptors drive depth | G2 | Garg et al.: opaque CNN features. Explainable-QML work attributes gates or uses classical surrogates |
| C3 | Fourier-feature surrogate applied to adaptive-depth models | G4 | Landman, Sweke et al.: fixed circuits only |

C3 is a methodological safeguard rather than a headline claim. It makes C1 and C2 credible.

Descriptor names in any interpretation (for example "curvature energy at smoothing multiplier 2", "Canny edge density") must follow the mathematical definitions in MetalDefectSSL `src/eamsc_bs/features.py` and manuscript sections 2.4–2.7, not informal labels.

## 3. Checkpoints before claiming novelty

| # | Check | Done? | Evidence |
|---|---|---|---|
| 1 | Read the noise-aware architecture-search paper (*Phys. Rev. A*, doi:10.1103/bbx6-my38) in full. Confirm it has no per-input depth selection. | No | |
| 2 | Follow every paper citing Garg et al. (2026) and check for per-image routing with noise. | No | |
| 3 | Check the actual experimental implementations of Kim et al. and Shinde et al., including the Supplementary Information and any code. | No | |
| 4 | Search IEEE Xplore, Scopus and conference proceedings (IEEE QCE, QTML, NeurIPS/ICML QML workshops). Terms: "input-adaptive quantum circuit", "conditional computation quantum", "dynamic quantum neural network", "noise-aware routing variational". | No | |
| 5 | Confirm that no study combines per-image, hardware-noise-conditioned depth routing with interpretable geometric features. | No | |

If any check finds the combination already published, record it here, then revise the contributions and the change log in `research_plan.md`.

## 4. Claims not to make

- That hybrid quantum-classical defect classification, adaptive circuit depth or noise-aware circuit design is new.
- Any accuracy advantage over the MetalDefectSSL classical reference (full-feature logistic regression, 97.57%) unless experiments establish it under `experimental_protocol.md`.
- "Quantum advantage" in any form, unless the quantum model beats the Fourier surrogate and the parameter-matched classical heads under the pre-specified tests.
- Resource savings in training. Adaptive-depth training simulates every depth; savings apply only to circuits executed at inference.
