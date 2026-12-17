# MetalDefectQML

**Adaptive hybrid quantum-classical learning with self-supervised and geometric feature fusion for steel surface defect classification**

MCA major project, Department of Master of Computer Applications, TKM College of Engineering, Kollam. Student: R. Pranav. Guide: Prof. Nadera Beevi S.

This project extends [MetalDefectSSL](https://github.com/r-pranav-git/MetalDefectSSL), which compared and fused handcrafted EAMSC-BS contour features with SimCLR self-supervised features. Here we ask whether variational quantum circuits, including circuits whose depth adapts to each image, add anything to that pipeline.

> **Status:** project setup. No experimental results yet.
> - **Implemented and unit-tested** (on synthetic data): data loading with split checks, compression, fixed-depth and adaptive-depth circuits (noise-free and noisy), parameter-matched baselines, training and statistics; experiments 00–02.
> - **Planned:** experiments 03–06 (`docs/research_plan.md`).
>
> Every result reported here will come from a script in `experiments/`, with its saved outputs in `results/`.

## Research questions

1. **RQ1: Information bottleneck.** How much classification performance is lost when the fused SimCLR + EAMSC-BS features are compressed to the 4–8 values a small quantum circuit can encode?
2. **RQ2: Quantum versus classical on identical inputs.** Does a variational quantum classifier outperform classical models that receive *exactly the same compressed input* and have a *matched number of trainable parameters*?
3. **RQ3: Adaptive depth.** Does a learned per-image circuit-depth controller (Gumbel-Softmax with a depth penalty, after Garg et al., 2026) improve accuracy or reduce circuit resources compared with fixed-depth circuits and random depth assignment?
4. **RQ4: Hybrid fusion.** Does joining the circuit's measurements to the classical features improve on the classical features alone?
5. **RQ5: Robustness and cost.** How do results change under simulated hardware noise, and what are the training and inference costs?

The hypotheses are tested with pre-specified comparisons. A null or negative answer to RQ2 is a valid outcome and will be reported as such.

## Design

```text
frozen NEU split (1,151 train / 360 val / 288 test, SHA-256 31aa935d6ccb...)
        |
  cached features from MetalDefectSSL
  SimCLR 512-D | EAMSC-BS 51-D | fusion 563-D | Edge 7-D + SimCLR (control)
        |
  compression to n = 4 / 6 / 8 values      (PCA fitted on train, or learned linear layer)
        |
  angle encoding -> variational circuit     (RY-RZ + CNOT ring, depth 1..D_max)
        |            ^
        |            depth controller (Gumbel-Softmax, loss = CE + lambda * E[depth])
  Pauli-Z expectations
        |
  [optional] concatenate with classical features -> linear classifier
```

**Baselines on identical inputs:** logistic regression and RBF-SVM on the compressed features; a classical MLP with the same number of trainable parameters as the quantum head; a classical bottleneck of the same width; full-feature logistic regression as the upper bound (97.57% on the NEU test partition in MetalDefectSSL).

**Ablations (adaptive model):** fixed depth d = 1…4, random depth routing, no depth penalty (λ = 0), quantum branch without classical fusion.

**Protocol:** the frozen split from MetalDefectSSL; model selection on validation macro-F1 only; the test partition evaluated once per configuration; at least 5 seeds per model; exact McNemar tests with Holm correction, paired bootstrap intervals and Wilson intervals; one locked evaluation on X-SDD at the end.

**Simulation:** PennyLane state-vector simulators (`default.qubit`, `lightning.qubit`) and a noisy mixed-state simulator (`default.mixed`). Any hardware run will be labelled as such; all other results are simulations.

## Repository layout

```text
src/metaldefectqml/   data loading (split-hash checks), compression, circuits, models, baselines, statistics
experiments/          numbered experiment scripts; each writes to results/<experiment>/
data/                 feature caches and split manifest (not committed; see data/README.md)
results/              CSV outputs, predictions, logs and figures from experiments
docs/                 research plan
tests/                unit tests that run on synthetic data
```

## Setup

```bash
pip install -r requirements.txt
pytest -q                                   # unit tests, synthetic data only
python experiments/00_verify_inputs.py      # checks data/ against the frozen split
```

Copy the input files listed in `data/README.md` from the MetalDefectSSL project first.

## Relation to prior work

- **MetalDefectSSL** (same authors): source of the split, the SimCLR and EAMSC-BS features, and the classical reference results.
- **METALYX 2.0 QNN pilot** (`MetalDefectSSL/notebooks/archive/METALYX_2_0_Final_Fair_Comparison_Corrected.ipynb`): a 4-qubit, 3-layer PennyLane QNN on PCA-4 inputs. On the test partition it reached 83.7 ± 2.8% (B-spline + SimCLR fusion, 5 seeds), against 87.2% for an RBF-SVM on the same four inputs and 96.5% for logistic regression on the full features. Experiment 01 reproduces this pilot as the starting point.
- **Garg et al. (2026)**, "Quantum-enhanced deep learning models for automated defect detection in materials", *Frontiers in Artificial Intelligence* 9:1872978, doi:10.3389/frai.2026.1872978: the source of the adaptive-depth design and of the parameter-matched ablation protocol.

## Licence

To be decided by the authors.
