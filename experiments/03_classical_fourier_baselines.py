"""Experiment 03: classical baselines and the Fourier-feature surrogate (RQ4; protocol sections 3-4).

For each representation and qubit count n, the features are compressed with the same train-fitted
PCA angle map the quantum models will use. On that identical input:
  - logistic regression and RBF-SVM (C selected on validation)
  - the Fourier surrogate: logistic regression on the full 3^n trigonometric basis, which
    contains every function a single-encoding-layer angle-encoded circuit can compute
  - parameter-matched MLPs, one per circuit depth d = 1..4 (ring ansatz parameter counts)
Also reported:
  - a same-width bottleneck network on the full standardised features
  - full-feature LR/SVM (the uncompressed reference)

Torch models use the training budget planned for the quantum models (25 epochs, batch 16, Adam
lr 0.02, epoch chosen on validation macro-F1), with seeds 0-4. Test predictions are saved for every
model and seed, for the paired tests in later experiments.

Usage:
  python experiments/03_classical_fourier_baselines.py
  python experiments/03_classical_fourier_baselines.py --quick                      # smoke test
  python experiments/03_classical_fourier_baselines.py --data-dir D --no-hash-check # synthetic data
"""
import argparse
from pathlib import Path

from _common import DATA_DIR, RunLog, output_dir

import numpy as np
import pandas as pd

from metaldefectqml.classical_baselines import (BottleneckMLP, FourierSurrogate, MatchedMLP,
                                                select_lr_svm, vqc_param_count)
from metaldefectqml.compress import PCAAngleMap, standardize
from metaldefectqml.data import SPLIT_SHA256, load_features
from metaldefectqml.models import count_params
from metaldefectqml.stats import metric_dict
from metaldefectqml.train import fit, predict, set_seed

TRAIN = dict(epochs=25, batch_size=16, lr=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', nargs='+', default=['eamsc51', 'simclr512', 'fusion563'])
    ap.add_argument('--qubits', type=int, nargs='+', default=[4, 6, 8])
    ap.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=TRAIN['epochs'])
    ap.add_argument('--data-dir', default=str(DATA_DIR))
    ap.add_argument('--no-hash-check', action='store_true', help='only for synthetic test data')
    ap.add_argument('--quick', action='store_true', help='1 rep, n=4, depth 1, seed 0, 2 epochs')
    a = ap.parse_args()
    if a.quick:
        a.reps, a.qubits, a.depths, a.seeds, a.epochs = a.reps[:1], [4], [1], [0], 2
    train_cfg = {**TRAIN, 'epochs': a.epochs}
    cfg = {'representations': a.reps, 'qubits': a.qubits, 'matched_depths': a.depths, 'seeds': a.seeds,
           'train': train_cfg, 'select_epoch_on': 'validation macro-F1', 'compression': 'PCAAngleMap [0, pi]',
           'data_dir': str(Path(a.data_dir)), 'hash_checked': not a.no_hash_check}
    out = output_dir('03_classical_fourier_baselines' + ('_quick' if a.quick else ''))
    log = RunLog(out, cfg)
    fs = load_features(a.data_dir, expected_sha=None if a.no_hash_check else SPLIT_SHA256)
    y = fs.y
    rows = []

    def record(rep, n, model, test_pred, val_f1, seed=None, depth_match=None, params=None, extra=None):
        m = metric_dict(y['test'], test_pred)
        rows.append({'representation': rep, 'n': n, 'model': model, 'matched_depth': depth_match,
                     'seed': seed, 'trainable_params': params, 'val_macro_f1': val_f1,
                     **{f'test_{k}': v for k, v in m.items()}, **(extra or {})})
        tag = f'{rep}_n{n}_{model}' + (f'_d{depth_match}' if depth_match else '') + (f'_seed{seed}' if seed is not None else '')
        pd.DataFrame({'filename': fs.names['test'], 'y_true': y['test'], 'y_pred': test_pred}).to_csv(
            out / 'predictions' / f'{tag}.csv', index=False)
        print(f'{tag:55s} test acc {m["accuracy"]:.4f}  val F1 {val_f1:.4f}')

    for rep in a.reps:
        parts = fs.representation(rep)
        # uncompressed reference
        for fam, (mdl, C, f1) in select_lr_svm(parts['train'], y['train'], parts['official_val'], y['official_val']).items():
            record(rep, parts['train'].shape[1], f'{fam}_full', mdl.predict(parts['test']), f1, extra={'C': C})
        Z = standardize(parts)
        for n in a.qubits:
            cm = PCAAngleMap(n).fit(parts['train'])
            A = {p: cm.transform(X) for p, X in parts.items()}
            ev = cm.explained_variance
            for fam, (mdl, C, f1) in select_lr_svm(A['train'], y['train'], A['official_val'], y['official_val']).items():
                record(rep, n, fam, mdl.predict(A['test']), f1, extra={'C': C, 'pca_variance': ev})
            sur = FourierSurrogate().fit(A['train'], y['train'], A['official_val'], y['official_val'])
            record(rep, n, 'FourierSurrogate', sur.predict(A['test']), sur.val_macro_f1_,
                   params=(sur.n_features_ + 1) * 6, extra={'C': sur.C_, 'n_fourier_features': sur.n_features_, 'pca_variance': ev})
            for seed in a.seeds:
                for d in a.depths:
                    set_seed(seed)
                    target = vqc_param_count(n, d, 'ring')
                    mlp = MatchedMLP(n, target, seed=seed)
                    hist = fit(mlp, A['train'], y['train'], seed=seed, val=(A['official_val'], y['official_val'], None, None),
                               select_on_val=True, **train_cfg)
                    record(rep, n, 'MatchedMLP', predict(mlp, A['test'])[0], hist[-1]['selected_val_macro_f1'], seed=seed,
                           depth_match=d, params=count_params(mlp), extra={'target_params': target, 'hidden': mlp.hidden})
                set_seed(seed)
                bn = BottleneckMLP(Z['train'].shape[1], n, seed=seed)
                hist = fit(bn, Z['train'], y['train'], seed=seed, val=(Z['official_val'], y['official_val'], None, None),
                           select_on_val=True, **train_cfg)
                record(rep, n, 'BottleneckMLP', predict(bn, Z['test'])[0], hist[-1]['selected_val_macro_f1'], seed=seed,
                       params=count_params(bn))

    df = pd.DataFrame(rows)
    df.to_csv(out / 'baseline_results.csv', index=False)
    summary = (df.groupby(['representation', 'n', 'model', 'matched_depth'], dropna=False)
                 .agg(test_acc_mean=('test_accuracy', 'mean'), test_acc_sd=('test_accuracy', 'std'),
                      test_f1_mean=('test_macro_f1', 'mean'), runs=('test_accuracy', 'count'),
                      params=('trainable_params', 'first')).reset_index())
    summary.to_csv(out / 'baseline_summary.csv', index=False)
    print(summary.to_string(index=False))
    log['n_rows'] = len(df)
    log.save()


if __name__ == '__main__':
    main()
