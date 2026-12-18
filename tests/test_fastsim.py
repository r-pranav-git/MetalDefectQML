"""The torch ring simulator must agree with PennyLane exactly (values and gradients)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from metaldefectqml.circuits import make_circuit  # noqa: E402
from metaldefectqml.fastsim import RingSimulator  # noqa: E402


@pytest.mark.parametrize('n', [1, 2, 3, 5, 6])
def test_values_match_pennylane_at_every_depth(n):
    torch.manual_seed(n)
    D = 4
    x = torch.rand(7, n, dtype=torch.float64) * np.pi
    w = 2 * np.pi * torch.rand(D, n, 2, dtype=torch.float64)
    fast = RingSimulator(n)(x, w)
    assert fast.shape == (7, D, n)
    pl = make_circuit(n, 'ring')
    for d in range(1, D + 1):
        ref = pl(x, w, d)
        assert torch.allclose(fast[:, d - 1], ref, atol=1e-10), (n, d, (fast[:, d - 1] - ref).abs().max())


def test_gradients_match_pennylane():
    torch.manual_seed(0)
    n, D = 4, 3
    x = torch.rand(5, n, dtype=torch.float64) * np.pi
    w0 = 2 * np.pi * torch.rand(D, n, 2, dtype=torch.float64)
    coef = torch.randn(D, n, dtype=torch.float64)
    w1 = w0.clone().requires_grad_(True)
    (RingSimulator(n)(x, w1) * coef).sum().backward()
    w2 = w0.clone().requires_grad_(True)
    pl = make_circuit(n, 'ring')
    sum((pl(x, w2, d) * coef[d - 1]).sum() for d in range(1, D + 1)).backward()
    assert torch.allclose(w1.grad, w2.grad, atol=1e-9)


def test_float32_mode_is_close():
    torch.manual_seed(1)
    x = torch.rand(4, 6) * np.pi
    w = 2 * np.pi * torch.rand(4, 6, 2)
    a = RingSimulator(6, dtype=torch.float32)(x, w)
    b = RingSimulator(6)(x.double(), w.double())
    assert a.dtype == torch.float32 and torch.allclose(a.double(), b, atol=1e-5)


def test_adaptive_model_fast_equals_pennylane():
    from metaldefectqml.models import AdaptiveDepthVQC
    x = torch.rand(9, 4) * np.pi
    outs = {}
    for sim in ['pennylane', 'fast']:
        torch.manual_seed(0)
        m = AdaptiveDepthVQC(4, max_depth=3, seed=0, simulator=sim, depth_cost=[1.0, 2.5, 4.0])
        m.eval()
        with torch.no_grad():
            logits, info = m(x)
        torch.manual_seed(5)
        m.train()
        tl, tinfo = m(x)
        outs[sim] = (logits, info, tl, tinfo)
    a, b = outs['pennylane'], outs['fast']
    assert torch.equal(a[1]['chosen_depth'], b[1]['chosen_depth'])
    assert torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[2], b[2], atol=1e-5)
    # expected cost uses the supplied costs, expected depth uses 1..D
    with torch.no_grad():
        pi = torch.softmax(m.controller(x), dim=1)
    assert torch.allclose(b[1]['expected_cost'], pi @ torch.tensor([1.0, 2.5, 4.0]), atol=1e-6)
    assert torch.allclose(b[1]['expected_depth'], pi @ torch.tensor([1.0, 2.0, 3.0]), atol=1e-6)


def test_fast_simulator_rejects_noise_and_other_ansatz():
    from metaldefectqml.models import AdaptiveDepthVQC
    with pytest.raises(ValueError):
        AdaptiveDepthVQC(3, simulator='fast', noise=0.01)
    with pytest.raises(ValueError):
        AdaptiveDepthVQC(3, simulator='fast', ansatz='sel')
