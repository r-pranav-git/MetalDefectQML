# Literature and novelty review (screening stage)

**Date:** 2026-12-17. **Status:** screening review, mostly at abstract level. The novelty statement in section 5 is a *candidate*. It must survive full-text reading of the closest papers (section 7) before it is claimed in a manuscript.

## 1. Method

Fourteen web searches, run on 2026-12-17, covered:
- quantum ML for steel and other industrial defects
- adaptive and dynamic circuit depth
- noise-aware circuit design and architecture search
- equivariant and symmetry-aware QML
- quantum ML on contour and curvature descriptors
- explainable QML
- classical dequantization of variational circuits
- benchmark studies of QML against classical baselines

Reading level for each entry:
- **F**: abstract plus a full-text summary.
- **A**: abstract or search snippet only.

Garg et al. (2026) was read in full (all 20 pages).

## 2. Papers screened (37)

### 2.1 Quantum ML for industrial and material defects

| # | Work | Method | Data | Adaptive depth | Hardware noise | Interpretable features | Read |
|---|---|---|---|---|---|---|---|
| 1 | Garg et al., *Front. Artif. Intell.* 9:1872978 (2026) | ResNet-18 features, linear projection to 6 qubits, RY/RZ + CNOT ring VQC, Gumbel-Softmax depth controller (1–4), loss CE + λ·E[depth], quantum + classical fusion | 12/13-class metal surface defects; 3-class fabric | **Per image**, from CNN features | **No**: noise-free `lightning.qubit` state vector. Future work names "noise-resilient routing" for specific processors | No (CNN features) | F |
| 2 | Bhowmik & Thapliyal, arXiv:2409.00228 (2024) | Transfer learning; dressed VQC replaces dense layers | NEU-DET, binary | No | Not stated in abstract | No | A |
| 3 | QSurfNet, *Quantum Inf. Process.* 22:179 (2023) | Hybrid quantum CNN | Surface defects | No | Not stated in abstract | No | A |
| 4 | QNNs for casting defects, *Quantum Inf. Process.* (2026), doi:10.1007/s11128-026-05113-4 | 8-qubit QNN (simulated) | GDXray castings | No | No (simulated) | No | A |
| 5 | Hybrid quantum-classical AI for welding defects, arXiv:2603.28995 / *Eng. Proc.* (2026) | Quantum kernel + VQLS; VQC | Weld images | No | Not stated | No | A |
| 6 | Quantum kernel for real-world manufacturing defects, arXiv:2212.08693 (2022) | PCA → quantum-kernel SVM | Manufacturing images | No | Not stated | No | A |
| 7 | Quantum artificial vision for defect detection, arXiv:2208.04988 (2022) | Quantum-kernel SVM | Manufacturing images | No | Not stated | No | A |
| 8 | Quantum kernel methods for industrial anomaly detection (OpenReview) | QSVM, small-data regime | Product images (PCA) | No | Not stated | No | A |
| 9 | Microphone image inspection, arXiv:2510.05594 | Quantum kernels on AR coefficients, one-class SVM | Acoustic inspection | No | Not stated | Partly (5 AR coefficients) | A |
| 10 | Quantum deep learning for steel-industry QC (ResearchGate, c. 2022) | Quantum DL vs classical DL | Steel surfaces | No | Not stated | No | A |

### 2.2 Noise-aware circuit design and depth

| # | Work | What it adapts | Granularity | Read |
|---|---|---|---|---|
| 11 | QuantumNAS, arXiv:2107.10845 | Circuit architecture and qubit mapping, using device noise feedback | Per task and device | A |
| 12 | Noise-aware QAS with variable-depth NSGA-II, *Phys. Rev. A*, doi:10.1103/bbx6-my38 (2026) | Architecture and depth under a noise model; expressibility vs hardware overhead | Per task | A |
| 13 | ZX-calculus QAS, arXiv:2609.29098 | Builds on #12 | Per task | A |
| 14 | FAQNAS, arXiv:2511.10062 | FLOPs-aware hybrid architecture search | Per task | A |
| 15 | QNAS, arXiv:2604.07013 | Architecture search for accurate, efficient QNNs | Per task | A |
| 16 | Kim, Araujo & Park, arXiv:2602.21953 (2026) | Depth-stratified intermediate measurements of pooled qubits feed a classical head; noise from IBM fake backends and calibration data | **Fixed** per model. Future work: "adaptive, circuit-aware" selection of measurement locations | F |
| 17 | Shinde, Meijer-van de Griend & Nurminen, arXiv:2603.21300 (2026) | Predicts the noisy-device accuracy drop from transpiled depth and class relative entropy, on many IBM/IQM backends and real devices | **Per model and backend** (diagnostic, not a routing method) | F |
| 18 | Adaptive noise-aware VQC (ANAVQC), ResearchGate (2026) | Adapts zero-noise extrapolation from calibration data | Per training run; 2-qubit, synthetic | A |
| 19 | ADAPT-VQC (MSc thesis, Univ. Minho) | Grows circuit depth during training | Per model | A |
| 20 | Quantum attention for language models, arXiv:2508.07026 (2025) | Depth predicted from input complexity (2–10 layers) | **Per input**, language-model component, noise not stated | A |
| 21 | Resource-efficient VQC, arXiv:2511.09204 | Cuts the number of circuit executions at inference | Per model | A |
| 22 | Adaptive non-local observable, arXiv:2504.13414 (2025) | Learnable measurement basis | Per model | A |
| 23 | PEC + ZNE for mid-circuit measurements, arXiv:2611.41265 | Error mitigation for mid-circuit measurement | Hardware technique | A |

### 2.3 Fair comparison and classical surrogates

| # | Work | Relevance | Read |
|---|---|---|---|
| 24 | Landman et al., arXiv:2210.13200 (ICLR 2023) | Approximates VQCs classically with random Fourier features, drawing frequencies from the encoding spectrum. Our surrogate control. | A |
| 25 | Sweke et al., arXiv:2309.11647 (*Quantum*, 2025) | Conditions under which random-Fourier-feature dequantization works and fails | A |
| 26 | Kernel-based dequantization without RFF, arXiv:2503.23931 (2025) | The kernels can often be evaluated exactly and classically | A |
| 27 | Benchmarking quantum-kernel SVMs on tabular data, arXiv:2604.18837 | 970 experiments; no significant quantum advantage over tuned linear/RBF kernels | A |
| 28 | Quantum kernel methods under scrutiny, arXiv:2409.04406 | Large benchmarking study | A |
| 29 | Benchmarking quantum kernels across diverse data, arXiv:2511.10831 (2025) | Tabular, image, time-series and graph data | A |

### 2.4 Symmetry, interpretability

| # | Work | Relevance | Read |
|---|---|---|---|
| 30 | p4m approximately equivariant QNN, arXiv:2310.02323 | Equivariant QCNN for images | A |
| 31 | Rotation-invariant VQC (C4), arXiv:2403.15031 | Cyclic-group invariant classifier | A |
| 32 | Rotationally equivariant QML, *PRX Quantum* 5, 030320 | Provably trainable 2-D rotation equivariance | A |
| 33 | Reflection-equivariant QNN, arXiv:2212.00264 | Reflection symmetry | A |
| 34 | Invariance and shortcut learning in QNNs, arXiv:2611.14368 | Symmetry helps only when the excluded information is uninformative | A |
| 35 | Shapley values over quantum circuit gates, *Quantum Mach. Intell.*, doi:10.1007/s42484-025-00254-8 | Gates as players, not input features | A |
| 36 | SHAP feature selection for QSVM/VQC, arXiv:2504.10673 (2025) | Attribution computed with a classical surrogate | A |
| 37 | Feature importance and explainability in QML, arXiv:2405.08917 (2024) | General QML feature importance | A |

No paper applies quantum ML to contour or curvature shape descriptors: the searches for this returned classical work only.

## 3. What is established (not claimable)

- Hybrid CNN + VQC classifiers for surface defects, including NEU (2, 3) and steel (1, 10).
- **Per-image adaptive circuit depth with a resource penalty** (1). A per-input depth predictor also appears outside defect classification (20).
- **Noise-aware choice of circuit architecture and depth at the task or device level** (11, 12), and noise diagnostics per model and backend (17).
- Depth-stratified intermediate measurements under IBM-calibration noise (16).
- Classical dequantization controls for VQCs (24–26), and benchmarks that find no advantage over tuned classical baselines (27–29).
- Equivariant QNNs for images (30–33).

## 4. Gaps (none of the 37 papers covers these)

| Gap | Nearest work | Difference |
|---|---|---|
| G1: per-image depth chosen with a **device-specific noise cost** | (1) is per image but noise-free; (11, 12) are noise-aware per task; (16, 17) are noise-aware but fixed or diagnostic | Unites per-input routing and hardware noise in one trained controller, as (1) requests and (16) suggests |
| G2: depth controller driven by **interpretable geometric descriptors**, with analysis of which properties demand deeper circuits | (1) uses opaque CNN features; (35–37) explain gates or use classical surrogates | Routing decisions become traceable to named measurements |
| G3: quantum learning on **contour and curvature descriptors**, including cyclic-symmetry-aware encodings | (30–33) treat image symmetries only | A new data modality for symmetry-aware QML |
| G4: a dequantization surrogate applied to **adaptive-depth** models | (24–26) cover fixed circuits only | Tests whether routing gains survive a matched classical model |

## 5. Candidate novelty statement (direction A, adopted; proposed contribution, not yet verified)

> We propose a variational quantum classifier whose circuit depth is selected **per input image** by a controller conditioned on **interpretable geometric descriptors** (EAMSC-BS). It is trained with a **device-specific noise cost** computed from transpiled gate counts and calibration error rates, rather than a uniform per-layer penalty. On steel surface defect classification we evaluate accuracy per executed gate under calibrated IBM noise models. We compare against a noise-unaware adaptive controller (Garg et al., 2026), fixed-depth circuits, random routing, parameter-matched classical heads and a matched Fourier-feature classical surrogate.

**Why this is stronger than our earlier abstract:** "adaptive QNN for steel defects" is already published (1). The new elements are the noise-conditioned objective (G1), the interpretable conditioning (G2) and the surrogate-controlled evaluation (G4). Each is either requested as future work by the closest papers or missing from all 37.

**Results that would still be publishable:**
- The noise-aware controller gives a better accuracy–gate trade-off under calibrated noise, even if full-feature classical models remain more accurate overall.
- A null result: noise-aware routing gives no gain once the Fourier surrogate is applied. Reported with the pre-specified protocol, this is publishable in a quantum-ML venue such as *Quantum Machine Intelligence* or *IEEE Transactions on Quantum Engineering*.

**Main risks:**
- A reviewer may call this a combination of known parts. G2 and the depth-versus-geometry analysis are what make it more than that, so they must be done thoroughly.
- Per-image routing on hardware needs one circuit compilation per depth (D_max circuits), not per image. This is feasible, but the cost must be reported.

## 6. Alternative (direction B, higher novelty, higher risk)

**Cyclic-symmetry-aware quantum learning on defect contours.**
- **Idea:** a closed contour's curvature sequence has no natural starting point (cyclic-shift symmetry) and can be traversed in either direction (reflection). An equivariant variational circuit on curvature samples would be the first QML treatment of contour descriptors (G3).
- **Risks:**
  - The contour-only B-spline descriptor reaches only 77.8% on NEU, and about 80% of inclusion images have no usable contour.
  - Classical invariant baselines, such as Fourier descriptor magnitudes, are strong and cheap.
  - (34) shows that symmetry helps only when the discarded information is irrelevant.
- **Assessment:** a good secondary study, but too risky as the main project.

## 7. Before the novelty can be claimed

**Decision (2026-12-17):** Direction A was adopted. Direction B is kept as a documented alternative only. The five verification checkpoints, and their completion status, are tracked in `novelty_statement.md`, section 3. Additional reading that supports them:
- Paper 20 (input-dependent depth in quantum attention): is noise considered?
- Papers 2, 3 and 5: methods sections, to confirm no adaptive depth and no noise cost.
- Papers citing (12) and (16) after their publication dates.
