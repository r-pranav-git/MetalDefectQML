"""Training and prediction for the torch models in ``models.py``."""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batches(n, batch_size, gen):
    idx = torch.randperm(n, generator=gen)
    for s in range(0, n, batch_size):
        yield idx[s:s + batch_size]


def _t(a):
    return None if a is None else torch.as_tensor(a, dtype=torch.float32)


def predict(model, X, C=None, CTRL=None, batch_size: int = 64):
    """Return (predictions, chosen depths or None, seconds)."""
    model.eval()
    X, C, CTRL = _t(X), _t(C), _t(CTRL)
    preds, depths = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            sl = slice(s, s + batch_size)
            kw = {'c': None if C is None else C[sl]}
            if CTRL is not None:
                kw['ctrl_in'] = CTRL[sl]
            logits, info = model(X[sl], **kw)
            preds.append(logits.argmax(1).numpy())
            if 'chosen_depth' in info:
                depths.append(info['chosen_depth'].numpy())
    return np.concatenate(preds), (np.concatenate(depths) if depths else None), time.perf_counter() - t0


def fit(model, X, y, C=None, CTRL=None, *, epochs: int = 25, batch_size: int = 16, lr: float = 0.02,
        depth_penalty: float = 0.0, seed: int = 0, val=None, select_on_val: bool = False):
    """Train with Adam and cross-entropy (+ depth_penalty * mean expected depth cost, if the model reports it).

    ``val`` = (Xv, yv, Cv, CTRLv). With ``select_on_val`` the weights from the epoch with the best
    validation macro-F1 are restored (validation is the selection set; the test set is never used here).
    Returns a list of per-epoch records.
    """
    gen = torch.Generator().manual_seed(seed)
    Xt, yt, Ct, CTt = _t(X), torch.as_tensor(y, dtype=torch.long), _t(C), _t(CTRL)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    history, best = [], (-1.0, None, 0)
    for epoch in range(1, epochs + 1):
        model.train()
        t0, tot, n_seen, correct, dsum = time.perf_counter(), 0.0, 0, 0, 0.0
        for b in _batches(len(Xt), batch_size, gen):
            kw = {'c': None if Ct is None else Ct[b]}
            if CTt is not None:
                kw['ctrl_in'] = CTt[b]
            logits, info = model(Xt[b], **kw)
            loss = ce(logits, yt[b])
            if depth_penalty and 'expected_depth' in info:
                # expected_cost = E[cost(d)] (device cost for noise-aware models, d otherwise)
                loss = loss + depth_penalty * info.get('expected_cost', info['expected_depth']).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(b)
            n_seen += len(b)
            correct += int((logits.argmax(1) == yt[b]).sum())
            if 'expected_depth' in info:
                dsum += float(info['expected_depth'].detach().sum())
        rec = {'epoch': epoch, 'loss': tot / n_seen, 'train_accuracy': correct / n_seen,
               'seconds': time.perf_counter() - t0}
        if dsum:
            rec['mean_expected_depth'] = dsum / n_seen
        if val is not None:
            Xv, yv, Cv, CTv = val
            pv, dv, _ = predict(model, Xv, Cv, CTv)
            rec['val_macro_f1'] = f1_score(yv, pv, average='macro', zero_division=0)
            if dv is not None:
                rec['val_mean_depth'] = float(dv.mean())
            if select_on_val and rec['val_macro_f1'] > best[0]:
                best = (rec['val_macro_f1'], copy.deepcopy(model.state_dict()), epoch)
        history.append(rec)
    if select_on_val and best[1] is not None:
        model.load_state_dict(best[1])
        history.append({'selected_epoch': best[2], 'selected_val_macro_f1': best[0]})
    return history
