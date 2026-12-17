"""Tests for the classical baselines, in particular that the Fourier surrogate's function class
contains every function the angle-encoded circuits can compute."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from metaldefectqml.circuits import make_circuit  # noqa: E402
from metaldefectqml.classical_baselines import (BottleneckMLP, FourierSurrogate,  # noqa: E402
                                                fourier_features, select_lr_svm, vqc_param_count)
from metaldefectqml.models import FixedDepthVQC, count_params  # noqa: E402


def test_fourier_basis_shape_and_values():
    X = np.array([[0.0, np.pi / 2]])
    F = fourier_features(X)
    assert F.shape == (1, 9)
    # order: [1, c0, s0] then x [1, c1, s1] -> F[:, k] for k = (j1)*3 + j0
    expected = np.array([1, 1, 0, 0, 0, 0, 1, 1, 0], dtype=float)   # c0=1, s0=0, c1=0, s1=1
    np.testing.assert_allclose(F[0], expected, atol=1e-12)
    with pytest.raises(ValueError):
        fourier_features(np.zeros((1, 12)), max_features=1000)


@pytest.mark.parametrize('ansatz,n,depth', [('ring', 3, 1), ('ring', 3, 3), ('sel', 3, 2), ('ring', 4, 2)])
def test_circuit_outputs_lie_exactly_in_fourier_span(ansatz, n, depth):
    """Least squares on the 3^n basis reproduces random circuits' expectations to machine precision."""
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    circ = make_circuit(n, ansatz)
    w = 2 * np.pi * torch.rand(depth, n, 2 if ansatz == 'ring' else 3, dtype=torch.float64)
    X = rng.uniform(0, np.pi, size=(4 * 3 ** n, n))
    q = circ(torch.tensor(X, dtype=torch.float64), w, depth).numpy()
    F = fourier_features(X)
    coef, *_ = np.linalg.lstsq(F, q, rcond=None)
    assert np.abs(F @ coef - q).max() < 1e-9
    # held-out points: the fitted expansion is the function itself, not an interpolation
    Xh = rng.uniform(0, np.pi, size=(50, n))
    qh = circ(torch.tensor(Xh, dtype=torch.float64), w, depth).numpy()
    assert np.abs(fourier_features(Xh) @ coef - qh).max() < 1e-9


def test_surrogate_learns_a_trigonometric_rule():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, size=(600, 3))
    y = (np.cos(X[:, 0]) * np.sin(X[:, 1]) > 0).astype(int) + 2 * (np.sin(X[:, 2]) > 0.8)
    s = FourierSurrogate().fit(X[:400], y[:400], X[400:500], y[400:500])
    assert s.n_features_ == 26
    assert (s.predict(X[500:]) == y[500:]).mean() > 0.9
    assert set(s.val_scores_) == set(s.C_grid)


def test_param_count_matches_model():
    for ansatz in ['ring', 'sel']:
        for n, d in [(4, 1), (6, 3), (8, 4)]:
            assert vqc_param_count(n, d, ansatz) == count_params(FixedDepthVQC(n, d, ansatz=ansatz))


def test_lr_svm_selection_and_bottleneck_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5))
    y = (X[:, 0] > 0).astype(int)
    out = select_lr_svm(X[:80], y[:80], X[80:], y[80:])
    assert set(out) == {'LR', 'SVM'}
    for model, C, f1 in out.values():
        assert C in (0.1, 1.0, 10.0) and 0 <= f1 <= 1
        assert model.predict(X[:3]).shape == (3,)
    logits, _ = BottleneckMLP(5, 4)(torch.rand(7, 5))
    assert logits.shape == (7, 6)
