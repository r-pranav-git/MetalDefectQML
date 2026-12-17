"""Experiment 00: verify that data/ holds the frozen MetalDefectSSL split and features.

Checks: split SHA-256, filename order in every cache, dimensions, finite values. Then reproduces
the MetalDefectSSL validation-selected logistic-regression test accuracies (same 10-candidate grid
as MetalDefectSSL Experiments 13-15) for SimCLR, EAMSC-BS and their fusion. Any mismatch stops here.
"""
from _common import DATA_DIR, RunLog, output_dir

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from metaldefectqml.data import load_features

# Test accuracies reported in MetalDefectSSL (Tables 3, 6; Experiment 15 cell A2).
REFERENCE = {'simclr512': 0.9271, 'eamsc51': 0.9271, 'fusion563': 0.9757}


def candidates(seed=42):
    def scaled(clf):
        return Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler()), ('clf', clf)])
    c = [scaled(LogisticRegression(C=C, max_iter=5000, class_weight='balanced', random_state=seed)) for C in [0.1, 1.0, 10.0]]
    c += [scaled(SVC(C=C, kernel='rbf', gamma='scale', class_weight='balanced')) for C in [0.1, 1.0, 10.0]]
    c += [Pipeline([('impute', SimpleImputer(strategy='median')),
                    ('clf', RandomForestClassifier(n_estimators=n, class_weight='balanced_subsample', random_state=seed, n_jobs=-1))]) for n in [300, 500]]
    c += [Pipeline([('impute', SimpleImputer(strategy='median')),
                    ('clf', ExtraTreesClassifier(n_estimators=n, class_weight='balanced', random_state=seed, n_jobs=-1))]) for n in [300, 500]]
    return c


def main():
    out = output_dir('00_data_validation')
    log = RunLog(out, {'reference_accuracies': REFERENCE})
    fs = load_features(DATA_DIR)
    print('Split and feature caches verified.')
    rows = []
    for rep, ref in REFERENCE.items():
        parts = fs.representation(rep)
        best = None
        for i, m in enumerate(candidates()):
            m = clone(m).fit(parts['train'], fs.y['train'])
            f1 = f1_score(fs.y['official_val'], m.predict(parts['official_val']), average='macro', zero_division=0)
            if best is None or f1 > best[0]:
                best = (f1, i, m)
        acc = float(np.mean(best[2].predict(parts['test']) == fs.y['test']))
        ok = abs(acc - ref) < 0.0005
        rows.append({'representation': rep, 'dimensions': parts['train'].shape[1], 'candidate_index': best[1],
                     'val_macro_f1': best[0], 'test_accuracy': acc, 'reference': ref, 'reproduced': ok})
        print(f'{rep:12s} test acc {acc:.4f} (reference {ref:.4f}) -> {"OK" if ok else "MISMATCH"}')
    df = pd.DataFrame(rows)
    df.to_csv(out / 'reproduction_check.csv', index=False)
    log['all_reproduced'] = bool(df['reproduced'].all())
    log.save()
    if not df['reproduced'].all():
        raise SystemExit('Reference accuracies not reproduced: do not run later experiments on these inputs.')


if __name__ == '__main__':
    main()
