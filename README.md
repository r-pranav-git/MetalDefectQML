# MetalDefectQML

**Noise-Aware, Geometry-Guided Adaptive-Depth Quantum Classifiers for Steel Surface Defect Classification** (working title)

MCA major project, Department of Master of Computer Applications, TKM College of Engineering, Kollam. Student: R. Pranav. Guide: Prof. Nadera Beevi S.

This project extends [MetalDefectSSL](https://github.com/r-pranav-git/MetalDefectSSL), which compared and fused handcrafted EAMSC-BS contour features with SimCLR self-supervised features for steel defect classification.

> **Status:** research direction defined; no experimental results yet. See `research_plan.md` for which experiments are implemented, pending or validated. Every reported result will come from a script in `experiments/`, with its outputs saved in `results/`.

## Research focus

Hybrid quantum-classical defect classifiers, and per-image adaptive circuit depth, are already published (Garg et al., 2026). This project investigates something narrower: **choosing the quantum circuit depth for each image using interpretable steel-defect geometry together with the target device's noise characteristics**, judged by the accuracy achieved for the quantum gates actually executed under realistic noise.

### Proposed contributions

These are proposed contributions, not established novelty; see `docs/novelty_statement.md` for the checks still pending.

1. **Noise-aware per-image depth routing** (main methodological contribution). A controller chooses circuit depth for each image, trained against a device-specific cost computed from transpiled gate counts and calibration error rates, rather than the uniform per-layer penalty used by Garg et al.
2. **Geometry-guided routing** (interpretability and domain contribution). The controller is conditioned on the 51 EAMSC-BS descriptors, so depth decisions can be traced to their defined geometric quantities.
3. **Classical Fourier-feature surrogate** (scientific control). A classical model with access to the same frequency spectrum as the quantum encoding tests whether the quantum component adds anything beyond a matched classical representation.

### Research questions

- **RQ1:** Does device-specific noise-aware depth selection improve classification robustness compared with noise-unaware adaptive-depth quantum classifiers?
- **RQ2:** Can EAMSC-BS geometric descriptors effectively guide per-image circuit-depth selection?
- **RQ3:** Does combining noise-aware and geometry-guided routing improve classification performance per executed quantum gate?
- **RQ4:** Does the proposed quantum model provide benefits beyond a matched classical Fourier-feature surrogate?

The controller receives geometric features and hardware-noise information, and each input is also tested on its own through ablations. A null answer to any question is a valid result and will be reported.

## Design

```text
frozen NEU split from MetalDefectSSL (1,151 train / 360 val / 288 test, SHA-256 31aa935d6ccb...)
        |
  EAMSC-BS 51-D geometric features ----+        device noise profile (calibration:
  (and SimCLR 512-D for comparisons)   |        gate errors, readout errors, transpiled
        |                              |        gate counts per depth)
  compression to n qubits              v                 |
        |                    depth controller <----------+
        |                    (per image, d in 1..D_max)
        v                              |
  angle encoding -> variational circuit of depth d -> Pauli-Z expectations -> classifier
        |
  training loss = cross-entropy + lambda * expected device cost of the chosen depth
```

Main evaluation: accuracy against mean executed (transpiled) gates per test image under calibrated noise models, reported as an accuracy–cost trade-off, plus the comparisons in `docs/experimental_protocol.md`. The classical reference from MetalDefectSSL (full-feature logistic regression, 97.57% on the NEU test partition) stays reported alongside every result. No improvement over it is claimed unless the experiments show one.

## Repository layout

```text
README.md                 this file
research_plan.md          experiment roadmap and status (implemented / pending / validated)
docs/
  literature_review.md    37-paper screening review and gap analysis
  novelty_statement.md    proposed contributions and the checks required before claiming novelty
  experimental_protocol.md  fair quantum-classical benchmarking rules
src/metaldefectqml/       data loading (split checks), compression, circuits, models, training, statistics
experiments/              numbered experiment scripts (only implemented ones exist)
data/                     feature caches and split manifest (not committed; see data/README.md)
results/                  experiment outputs
tests/                    unit tests on synthetic data
```

`research_plan.md` describes a planned package reorganisation (feature extraction, quantum models, adaptive controller, noise models, classical baselines). It will be done together with the implementation of those components, not ahead of it.

## Setup

```bash
pip install -r requirements.txt
pytest -q                                   # unit tests, synthetic data only
python experiments/00_data_validation.py     # checks data/ against the frozen split
```

Copy the input files listed in `data/README.md` from the MetalDefectSSL project first.

## Key references

- Garg A. et al. (2026). Quantum-enhanced deep learning models for automated defect detection in materials. *Frontiers in Artificial Intelligence* 9:1872978. doi:10.3389/frai.2026.1872978
- Landman J. et al. (2023). Classically approximating variational quantum machine learning with random Fourier features. ICLR 2023. arXiv:2210.13200
- MetalDefectSSL (same authors): split, features and classical reference results.

The full list is in `docs/literature_review.md`.

## Licence

To be decided by the authors.
