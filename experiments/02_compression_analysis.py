"""Experiment 02 (RQ1): how much accuracy is lost by compressing features to circuit size?

For each representation and n in {2, 4, 6, 8, 16, 32}: StandardScaler -> PCA(n) -> angle map (fitted
on train), then logistic regression and RBF-SVM (C in {0.1, 1, 10}, selected on validation macro-F1)
on the compressed features. The full-dimensional features with the same classifiers give the reference.
Classical only: no quantum circuit is involved. Runs on CPU in minutes.
"""
from _common import DATA_DIR, RunLog, output_dir

import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from metaldefectqml.compress import PCAAngleMap
from metaldefectqml.data import load_features
from metaldefectqml.stats import metric_dict, wilson

REPS = ['simclr512', 'eamsc51', 'fusion563', 'edge7_simclr519']
NS = [2, 4, 6, 8, 16, 32]


def grid():
    g = []
    for C in [0.1, 1.0, 10.0]:
        g.append(('LR', C, Pipeline([('s', StandardScaler()), ('c', LogisticRegression(C=C, max_iter=5000, class_weight='balanced', random_state=42))])))
    for C in [0.1, 1.0, 10.0]:
        g.append(('SVM', C, Pipeline([('s', StandardScaler()), ('c', SVC(C=C, kernel='rbf', gamma='scale', class_weight='balanced'))])))
    return g


def evaluate(Xtr, ytr, Xva, yva, Xte, yte):
    rows = []
    for family in ['LR', 'SVM']:
        best = None
        for fam, C, m in grid():
            if fam != family:
                continue
            m = clone(m).fit(Xtr, ytr)
            f1 = f1_score(yva, m.predict(Xva), average='macro', zero_division=0)
            if best is None or f1 > best[0]:
                best = (f1, C, m)
        pred = best[2].predict(Xte)
        met = metric_dict(yte, pred)
        k = int((pred == yte).sum())
        lo, hi = wilson(k, len(yte))
        rows.append({'classifier': family, 'C': best[1], 'val_macro_f1': best[0],
                     **{f'test_{a}': b for a, b in met.items()}, 'test_correct': k,
                     'wilson_low': lo, 'wilson_high': hi})
    return rows


def main():
    out = output_dir('02_compression_analysis')
    log = RunLog(out, {'representations': REPS, 'n_components': NS})
    fs = load_features(DATA_DIR)
    y = fs.y
    rows = []
    for rep in REPS:
        parts = fs.representation(rep)
        for r in evaluate(parts['train'], y['train'], parts['official_val'], y['official_val'], parts['test'], y['test']):
            rows.append({'representation': rep, 'n': parts['train'].shape[1], 'compression': 'none', 'pca_variance': 1.0, **r})
        for n in NS:
            cm = PCAAngleMap(n).fit(parts['train'])
            A = {p: cm.transform(X) for p, X in parts.items()}
            for r in evaluate(A['train'], y['train'], A['official_val'], y['official_val'], A['test'], y['test']):
                rows.append({'representation': rep, 'n': n, 'compression': 'pca_angle', 'pca_variance': cm.explained_variance, **r})
            print(f'{rep:16s} n={n:3d} done')
    df = pd.DataFrame(rows)
    df.to_csv(out / 'bottleneck_results.csv', index=False)
    print(df.pivot_table(index=['representation', 'n'], columns='classifier', values='test_accuracy').round(4).to_string())
    log.save()


if __name__ == '__main__':
    main()
