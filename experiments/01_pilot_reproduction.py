"""Experiment 01: reproduce the METALYX 2.0 four-qubit QNN pilot with this code base.

Pilot configuration (MetalDefectSSL/notebooks/archive/METALYX_2_0_Final_Fair_Comparison_Corrected.ipynb):
StandardScaler -> PCA-4 -> min-max angle map to [0, pi] (fitted on train); AngleEmbedding(Y) +
StronglyEntanglingLayers x 3 on 4 qubits; Pauli-Z expectations -> Linear(4, 6); Adam lr 0.02,
batch 16, 25 epochs, no early stopping; seeds 0-4; analytic default.qubit simulator.

Pilot test accuracies (mean +/- SD over 5 seeds): B-spline 0.7132 +/- 0.0247, SimCLR 0.8167 +/- 0.0188,
SimCLR + B-spline 0.8368 +/- 0.0280. Agreement within seed variation is the success criterion. Exact
equality is not expected: library versions differ, and the pilot's SimCLR embeddings may come from a
different checkpoint than the MetalDefectSSL Experiment 12 caches used here.

Usage: python experiments/01_pilot_reproduction.py [--seeds 0 1 2 3 4] [--epochs 25] [--quick]
"""
import argparse

from _common import DATA_DIR, RunLog, output_dir

import numpy as np
import pandas as pd

from metaldefectqml.compress import PCAAngleMap
from metaldefectqml.data import load_features
from metaldefectqml.models import FixedDepthVQC, count_params
from metaldefectqml.stats import metric_dict
from metaldefectqml.train import fit, predict, set_seed

PILOT = {'bspline10': (0.7132, 0.0247), 'simclr512': (0.8167, 0.0188), 'simclr512_bspline10': (0.8368, 0.0280)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--quick', action='store_true', help='1 seed, 2 epochs: smoke test only')
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.epochs = [0], 2
    cfg = dict(n_qubits=4, depth=3, ansatz='sel', angle_range=[0, float(np.pi)], epochs=a.epochs,
               batch_size=16, lr=0.02, seeds=a.seeds, representations=list(PILOT))
    out = output_dir('01_pilot_reproduction' + ('_quick' if a.quick else ''))
    log = RunLog(out, cfg)
    fs = load_features(DATA_DIR)
    rows = []
    for rep in PILOT:
        parts = fs.representation(rep)
        cm = PCAAngleMap(4).fit(parts['train'])
        A = {p: cm.transform(X) for p, X in parts.items()}
        for seed in a.seeds:
            set_seed(seed)
            model = FixedDepthVQC(4, 3, ansatz='sel', seed=seed)
            hist = fit(model, A['train'], fs.y['train'], epochs=a.epochs, batch_size=16, lr=0.02, seed=seed)
            pte, _, t_inf = predict(model, A['test'])
            pva, _, _ = predict(model, A['official_val'])
            m = metric_dict(fs.y['test'], pte)
            rows.append({'representation': rep, 'seed': seed, 'pca_variance': cm.explained_variance,
                         'trainable_params': count_params(model), **{f'test_{k}': v for k, v in m.items()},
                         'val_macro_f1': metric_dict(fs.y['official_val'], pva)['macro_f1'],
                         'train_seconds': sum(h['seconds'] for h in hist), 'test_inference_seconds': t_inf})
            pd.DataFrame(hist).to_csv(out / 'logs' / f'{rep}_seed{seed}_history.csv', index=False)
            pd.DataFrame({'filename': fs.names['test'], 'y_true': fs.y['test'], 'y_pred': pte}).to_csv(
                out / 'predictions' / f'{rep}_seed{seed}_test.csv', index=False)
            print(f'{rep:20s} seed {seed}: test acc {m["accuracy"]:.4f}')
    df = pd.DataFrame(rows)
    df.to_csv(out / 'per_seed_results.csv', index=False)
    summ = df.groupby('representation')['test_accuracy'].agg(['mean', 'std', 'count']).reset_index()
    summ['pilot_mean'] = summ['representation'].map(lambda r: PILOT[r][0])
    summ['pilot_sd'] = summ['representation'].map(lambda r: PILOT[r][1])
    summ['within_2sd_of_pilot'] = (summ['mean'] - summ['pilot_mean']).abs() <= 2 * summ['pilot_sd']
    summ.to_csv(out / 'summary_vs_pilot.csv', index=False)
    print(summ.to_string(index=False))
    log['summary'] = summ.to_dict('records')
    log.save()


if __name__ == '__main__':
    main()
