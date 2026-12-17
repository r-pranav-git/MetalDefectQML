"""Standard classical baselines: LR/SVM with validation selection, same-width bottleneck network."""
from __future__ import annotations

import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..circuits import WEIGHTS_PER_QUBIT

C_GRID = (0.1, 1.0, 10.0)


def vqc_param_count(n_qubits: int, depth: int, ansatz: str = 'ring', n_classes: int = 6) -> int:
    """Trainable parameters of ``FixedDepthVQC``: circuit weights + linear readout."""
    return depth * n_qubits * WEIGHTS_PER_QUBIT[ansatz] + (n_qubits + 1) * n_classes


def select_lr_svm(Xtr, ytr, Xva, yva, seed: int = 42) -> dict:
    """Fit LR and RBF-SVM for each C; per family keep the candidate with best validation macro-F1.

    Returns {family: (fitted model, C, val_macro_f1)}.
    """
    grid = {
        'LR': lambda C: LogisticRegression(C=C, max_iter=5000, class_weight='balanced', random_state=seed),
        'SVM': lambda C: SVC(C=C, kernel='rbf', gamma='scale', class_weight='balanced'),
    }
    out = {}
    for fam, make in grid.items():
        best = None
        for C in C_GRID:
            m = Pipeline([('s', StandardScaler()), ('c', make(C))]).fit(Xtr, ytr)
            f1 = f1_score(yva, m.predict(Xva), average='macro', zero_division=0)
            if best is None or f1 > best[2]:
                best = (m, C, f1)
        out[fam] = best
    return out


class BottleneckMLP(nn.Module):
    """Full standardised features -> Linear(D, width) -> tanh -> Linear(width, n_classes).

    A learned classical compression to the same width as the qubit count.
    """

    def __init__(self, d_in: int, width: int, n_classes: int = 6, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.body = nn.Sequential(nn.Linear(d_in, width), nn.Tanh())
        self.head = nn.Linear(width, n_classes)

    def forward(self, x, c=None):
        return self.head(self.body(x)), {}
