"""Classical Fourier-feature surrogate for angle-encoded variational circuits (protocol section 4).

With RY(x_i) angle encoding on qubit i and a single encoding layer, every Pauli-Z expectation of
the circuit (for any trainable unitary that follows) is a linear combination of the 3^n functions

    phi_S(x) = prod_i f_i(x_i),   f_i in {1, cos x_i, sin x_i}.

A linear readout of the expectations stays in that span, so a linear model on these features can
represent every function the fixed-encoding circuit can. ``tests/test_fourier.py`` checks this
numerically against PennyLane circuits.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def fourier_features(X: np.ndarray, max_features: int = 20000) -> np.ndarray:
    """Map angles X (N, n) to the 3^n trigonometric product basis (N, 3^n), constant term first."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[1]
    if 3 ** n > max_features:
        raise ValueError(f'3^{n} = {3 ** n} features exceeds max_features={max_features}; '
                         'use random Fourier features from the same spectrum instead')
    F = np.ones((X.shape[0], 1))
    for i in range(n):
        c, s = np.cos(X[:, i:i + 1]), np.sin(X[:, i:i + 1])
        F = np.hstack([F, F * c, F * s])
    return F


def n_fourier_features(n_qubits: int) -> int:
    return 3 ** n_qubits


class FourierSurrogate:
    """Multinomial logistic regression on the full Fourier basis; regularisation chosen on validation.

    The constant feature is dropped (the intercept covers it) and the rest are standardised with
    training statistics, so that one C grid works across qubit counts.
    """

    # 0.001 added on 2026-12-17 (see research_plan.md change log): at n = 8 the 6,560-feature basis
    # outnumbers the 1,151 training images and 0.01 was the strongest regularisation available.
    def __init__(self, C_grid=(0.001, 0.01, 0.1, 1.0, 10.0), max_iter: int = 5000, random_state: int = 42):
        self.C_grid, self.max_iter, self.random_state = tuple(C_grid), max_iter, random_state

    def _phi(self, X):
        F = fourier_features(X)[:, 1:]
        return (F - self.mu_) / self.sd_

    def fit(self, X_train, y_train, X_val, y_val):
        F = fourier_features(X_train)[:, 1:]
        self.mu_, sd = F.mean(axis=0), F.std(axis=0)
        self.sd_ = np.where(sd == 0, 1.0, sd)
        Ft, Fv = (F - self.mu_) / self.sd_, self._phi(X_val)
        self.val_scores_ = {}
        best = None
        for C in self.C_grid:
            m = LogisticRegression(C=C, max_iter=self.max_iter, class_weight='balanced',
                                   random_state=self.random_state).fit(Ft, y_train)
            f1 = f1_score(y_val, m.predict(Fv), average='macro', zero_division=0)
            self.val_scores_[C] = f1
            if best is None or f1 > best[0]:
                best = (f1, C, m)
        self.val_macro_f1_, self.C_, self.model_ = best
        self.n_features_ = Ft.shape[1]
        return self

    def predict(self, X):
        return self.model_.predict(self._phi(X))
