"""Compression of high-dimensional features to circuit-sized inputs (fit on training data only)."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class PCAAngleMap:
    """StandardScaler -> PCA(n) -> per-component min-max map to [a0, a1], clipped.

    Identical to the METALYX 2.0 pilot preprocessing: scaler, PCA and the angle range are fitted
    on the training partition only; other partitions are transformed and clipped to that range.
    """

    def __init__(self, n_components: int, angle_range=(0.0, float(np.pi)), random_state: int = 42):
        self.n_components = n_components
        self.angle_range = angle_range
        self.random_state = random_state

    def fit(self, X_train: np.ndarray):
        self.scaler_ = StandardScaler().fit(X_train)
        Z = self.scaler_.transform(X_train)
        self.pca_ = PCA(n_components=self.n_components, random_state=self.random_state).fit(Z)
        R = self.pca_.transform(Z)
        self.lo_, hi = R.min(axis=0), R.max(axis=0)
        self.span_ = np.where((hi - self.lo_) == 0, 1.0, hi - self.lo_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        R = self.pca_.transform(self.scaler_.transform(X))
        a0, a1 = self.angle_range
        return (a0 + np.clip((R - self.lo_) / self.span_, 0, 1) * (a1 - a0)).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    @property
    def explained_variance(self) -> float:
        return float(self.pca_.explained_variance_ratio_.sum())


def standardize(parts: dict[str, np.ndarray], fit_on: str = 'train') -> dict[str, np.ndarray]:
    """Standardise every partition with statistics from the training partition only."""
    sc = StandardScaler().fit(parts[fit_on])
    return {p: sc.transform(X).astype(np.float32) for p, X in parts.items()}
