"""Statistics for paired classifier comparison (same implementations as MetalDefectSSL Experiment 15)."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score


def metric_dict(y, p) -> dict[str, float]:
    return {'accuracy': accuracy_score(y, p), 'balanced_accuracy': balanced_accuracy_score(y, p),
            'macro_precision': precision_score(y, p, average='macro', zero_division=0),
            'macro_recall': recall_score(y, p, average='macro', zero_division=0),
            'macro_f1': f1_score(y, p, average='macro', zero_division=0)}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return float('nan'), float('nan')
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(y, pa, pb) -> dict[str, float]:
    """Exact two-sided McNemar test on the discordant pairs."""
    y, pa, pb = map(np.asarray, (y, pa, pb))
    a, b = pa == y, pb == y
    ao, bo = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = ao + bo
    p = 1.0 if n == 0 else float(binomtest(min(ao, bo), n=n, p=0.5).pvalue)
    return {'a_only_correct': ao, 'b_only_correct': bo, 'mcnemar_exact_p': p}


def holm_adjust(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_bootstrap_acc(y, pa, pb, B: int = 5000, seed: int = 20261207) -> tuple[float, float, float]:
    """Accuracy difference (a - b) with a paired percentile bootstrap 95% interval."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    n = len(y)
    ca, cb = (pa == y).astype(float), (pb == y).astype(float)
    idx = rng.integers(0, n, size=(B, n))
    d = ca[idx].mean(axis=1) - cb[idx].mean(axis=1)
    return float(ca.mean() - cb.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))
