"""Unit tests on synthetic data (no MetalDefectSSL files needed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from metaldefectqml import data as D  # noqa: E402
from metaldefectqml.circuits import gate_counts, make_circuit  # noqa: E402
from metaldefectqml.compress import PCAAngleMap  # noqa: E402
from metaldefectqml.models import AdaptiveDepthVQC, FixedDepthVQC, MatchedMLP, count_params  # noqa: E402
from metaldefectqml.stats import holm_adjust, mcnemar_exact, paired_bootstrap_acc, wilson  # noqa: E402
from metaldefectqml.train import fit, predict, set_seed  # noqa: E402


# ---------- data ----------
def _fake_data(tmp: Path, n=(30, 12, 12), shuffle_cache=False):
    rng = np.random.default_rng(0)
    names = {}
    for p, k in zip(['train', 'official_val', 'test'], n):
        names[p] = [f'{D.CLASS_NAMES[i % 6]}_{p}_{i}.jpg' for i in range(k)]
    (tmp / 'splits.json').write_text(json.dumps({'42': {p: [{'filename': f'x/{f}'} for f in v] for p, v in names.items()}}))
    tag = D.split_digest(names)[:12]
    for p, v in names.items():
        fn = np.array(v)
        if shuffle_cache and p == 'test':
            fn = fn[::-1]
        np.savez(tmp / f'bspline_{p}_claheNone.npz', X=rng.normal(size=(len(v), 10)), filenames=fn)
        np.savez(tmp / f'eamsc_blocks_{p}.npz', E=rng.normal(size=(len(v), 7)), M=rng.normal(size=(len(v), 24)),
                 G=rng.normal(size=(len(v), 10)), filenames=np.array(v))
        np.savez(tmp / f'simclr512_{p}_{tag}.npz', X=rng.normal(size=(len(v), 512)), filenames=np.array(v))
    return names


def test_load_features_and_representations(tmp_path):
    names = _fake_data(tmp_path)
    fs = D.load_features(tmp_path, expected_sha=None)
    assert fs.names == names
    dims = {'bspline10': 10, 'edge7': 7, 'eamsc51': 51, 'simclr512': 512, 'fusion563': 563,
            'edge7_simclr519': 519, 'simclr512_bspline10': 522}
    for rep, d in dims.items():
        assert fs.representation(rep)['train'].shape == (30, d)
    np.testing.assert_array_equal(fs.representation('fusion563')['test'][:, 51:], fs.blocks['S512']['test'])
    assert list(fs.y['train'][:6]) == [0, 1, 2, 3, 4, 5]


def test_wrong_split_hash_is_rejected(tmp_path):
    _fake_data(tmp_path)
    with pytest.raises(AssertionError):
        D.load_split(tmp_path / 'splits.json', expected_sha='0' * 64)


def test_cache_order_mismatch_is_rejected(tmp_path):
    _fake_data(tmp_path, shuffle_cache=True)
    with pytest.raises(AssertionError, match='filename order'):
        D.load_features(tmp_path, expected_sha=None)


# ---------- compression ----------
def test_pca_angle_map_fitted_on_train_only():
    rng = np.random.default_rng(1)
    Xtr, Xte = rng.normal(size=(50, 20)), 10 * rng.normal(size=(20, 20))
    cm = PCAAngleMap(4).fit(Xtr)
    A = cm.transform(Xtr)
    assert A.shape == (50, 4) and A.min() >= 0 and A.max() <= np.pi + 1e-6
    assert np.isclose(A.min(axis=0), 0).all() and np.isclose(A.max(axis=0), np.pi).all()
    B = cm.transform(Xte)  # out-of-range test values are clipped, not refitted
    assert B.min() >= 0 and B.max() <= np.pi + 1e-6
    cm2 = PCAAngleMap(4).fit(Xtr)
    np.testing.assert_allclose(cm2.transform(Xte), B)


# ---------- statistics ----------
def test_statistics_known_values():
    np.testing.assert_allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    lo, hi = wilson(267, 288)
    assert abs(lo - 0.8911) < 1e-3 and abs(hi - 0.9518) < 1e-3   # MetalDefectSSL Table 3
    y = np.zeros(288, int)
    pa, pb = y.copy(), y.copy()
    pa[:3], pb[3:20] = 1, 1        # a wrong on 3, b wrong on 17 -> b/c = 17/3 as in Table 6
    r = mcnemar_exact(y, pa, pb)
    assert (r['a_only_correct'], r['b_only_correct']) == (17, 3)
    assert abs(r['mcnemar_exact_p'] - 0.0026) < 1e-4
    d, lo, hi = paired_bootstrap_acc(y, pa, pb, B=2000)
    assert abs(d - 14 / 288) < 1e-12 and lo < d < hi


# ---------- circuits ----------
@pytest.mark.parametrize('ansatz', ['ring', 'sel'])
def test_circuit_shapes_depth_and_gradients(ansatz):
    torch.manual_seed(0)
    circ = make_circuit(3, ansatz)
    wpq = 2 if ansatz == 'ring' else 3
    w = torch.rand(4, 3, wpq, requires_grad=True)
    x = torch.rand(5, 3) * np.pi
    q1, q2 = circ(x, w, 1), circ(x, w, 2)
    assert q1.shape == (5, 3) and q1.abs().max() <= 1 + 1e-6
    assert not torch.allclose(q1, q2)
    q2.sum().backward()
    assert torch.isfinite(w.grad).all()
    assert torch.all(w.grad[2:] == 0)         # layers beyond the executed depth get no gradient
    assert w.grad[:2].abs().sum() > 0
    with pytest.raises(ValueError):
        circ(x, w, 5)


def test_backprop_matches_parameter_shift():
    w = torch.rand(2, 3, 2, dtype=torch.float64)
    x = torch.rand(2, 3, dtype=torch.float64) * np.pi
    grads = []
    for dm in ['backprop', 'parameter-shift']:
        ww = w.clone().requires_grad_(True)
        (make_circuit(3, 'ring', diff_method=dm)(x, ww, 2) ** 2).sum().backward()
        grads.append(ww.grad)
    assert (grads[0] - grads[1]).abs().max() < 1e-6


def test_noisy_circuit_runs_and_shrinks_expectations():
    w = torch.rand(2, 2, 2)
    x = torch.rand(3, 2) * np.pi
    clean = make_circuit(2, 'ring')(x, w, 2)
    noisy = make_circuit(2, 'ring', noise=0.2)(x, w, 2)
    assert noisy.shape == clean.shape
    assert noisy.abs().sum() < clean.abs().sum()


def test_gate_counts():
    assert gate_counts(6, 3, 'ring') == {'single_qubit': 36, 'cnot': 18, 'encoding': 6}


# ---------- models ----------
def test_adaptive_depth_forward_matches_selected_depth_and_trains_controller():
    set_seed(0)
    m = AdaptiveDepthVQC(3, max_depth=3, controller_dim=3, seed=0)
    x = torch.rand(8, 3) * np.pi
    m.train()
    logits, info = m(x)
    assert logits.shape == (8, 6)
    (logits.sum() + info['expected_depth'].sum()).backward()
    assert m.controller[0].weight.grad.abs().sum() > 0   # gradient reaches the controller
    m.eval()
    with torch.no_grad():
        logits_e, info_e = m(x)
        q_ref = torch.stack([m.circuit(x[i:i + 1], m.q_weights, int(d))[0]
                             for i, d in enumerate(info_e['chosen_depth'])])
        np.testing.assert_allclose(logits_e.numpy(), m.readout(q_ref).numpy(), atol=1e-5)
    assert ((info_e['expected_depth'] >= 1) & (info_e['expected_depth'] <= 3)).all()


def test_random_routing_has_no_controller():
    m = AdaptiveDepthVQC(2, max_depth=2, routing='random', seed=0)
    assert m.controller is None
    logits, info = m.eval()(torch.rand(4, 2))
    assert logits.shape == (4, 6) and set(info['chosen_depth'].tolist()) <= {1, 2}


def test_matched_mlp_parameter_count():
    q = FixedDepthVQC(6, 4, ansatz='ring', seed=0)
    target = count_params(q)                       # 4*6*2 + (6*6+6) = 90
    assert target == 90
    mlp = MatchedMLP(6, target)
    assert abs(count_params(mlp) - target) <= (6 + 1 + 6)  # within one hidden unit


def test_fit_learns_a_separable_toy_problem():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(2), 20)
    X = np.where(y[:, None] == 0, 0.3, 2.8) + 0.1 * rng.normal(size=(40, 2))
    set_seed(0)
    m = FixedDepthVQC(2, 1, n_classes=2, seed=0)
    hist = fit(m, X, y, epochs=30, batch_size=8, lr=0.1, seed=0, val=(X, y, None, None), select_on_val=True)
    pred, _, _ = predict(m, X)
    assert hist[0]['loss'] > hist[29]['loss']
    assert (pred == y).mean() >= 0.95
    assert 'selected_epoch' in hist[-1]


def test_learned_projection_encoding():
    set_seed(0)
    m = FixedDepthVQC(4, 2, seed=0, in_dim=20)
    assert count_params(m) == 2 * 4 * 2 + (4 + 1) * 6 + (20 + 1) * 4
    x = torch.randn(5, 20) * 10
    ang = m.encode(x)
    assert ang.shape == (5, 4) and ang.abs().max() <= np.pi / 2 + 1e-6
    logits, _ = m(x)
    logits.sum().backward()
    assert m.proj.weight.grad.abs().sum() > 0          # gradients reach the projection
    # without in_dim the model is unchanged (pilot reproduction relies on this)
    set_seed(3); a = FixedDepthVQC(4, 3, ansatz='sel', seed=3)
    set_seed(3); b = FixedDepthVQC(4, 3, ansatz='sel', seed=3, in_dim=None)
    assert a.proj is None and torch.equal(a.readout.weight, b.readout.weight)
