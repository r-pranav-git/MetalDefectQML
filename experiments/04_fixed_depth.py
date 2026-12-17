"""Experiment 04: fixed-depth variational quantum classifiers (noise-free reference for RQ1-RQ4).

Ring ansatz (RY-RZ per qubit + CNOT ring per layer), Pauli-Z expectations, linear readout.
For each representation, qubit count n and depth d = 1..4, two input encodings:
  - pca:     the same train-fitted PCA angle map as experiment 03 (identical input to its
             LR / SVM / Fourier surrogate / matched-MLP baselines)
  - learned: a trainable linear projection of the standardised full features to n angles,
             (pi/2) tanh(Wx + b), as in Garg et al. (2026); classical comparator is the
             same-width BottleneckMLP of experiment 03
Training: Adam lr 0.02, batch 16, 25 epochs, epoch chosen on validation macro-F1, seeds 0-4.
Per-image test predictions, histories, parameter and gate counts are saved per run.

The run is resumable: finished runs (logs/runs/<tag>.json) are skipped, so an interrupted run
can be restarted with the same command.

Usage:
  python experiments/04_fixed_depth.py                              # everything (several hours)
  python experiments/04_fixed_depth.py --qubits 6                   # main configuration first
  python experiments/04_fixed_depth.py --quick                      # smoke test
"""
import argparse
import json
import time
from pathlib import Path

from _common import DATA_DIR, RunLog, output_dir

import pandas as pd

from metaldefectqml.circuits import gate_counts
from metaldefectqml.compress import PCAAngleMap, standardize
from metaldefectqml.data import SPLIT_SHA256, load_features
from metaldefectqml.models import FixedDepthVQC, count_params
from metaldefectqml.stats import metric_dict
from metaldefectqml.train import fit, predict, set_seed

TRAIN = dict(epochs=25, batch_size=16, lr=0.02)
ANSATZ = 'ring'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', nargs='+', default=['fusion563'])
    ap.add_argument('--qubits', type=int, nargs='+', default=[4, 6, 8])
    ap.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--encodings', nargs='+', default=['pca', 'learned'], choices=['pca', 'learned'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=TRAIN['epochs'])
    ap.add_argument('--data-dir', default=str(DATA_DIR))
    ap.add_argument('--no-hash-check', action='store_true', help='only for synthetic test data')
    ap.add_argument('--quick', action='store_true', help='n=4, depth 1, seed 0, 2 epochs')
    a = ap.parse_args()
    if a.quick:
        a.qubits, a.depths, a.seeds, a.epochs = [4], [1], [0], 2
    train_cfg = {**TRAIN, 'epochs': a.epochs}
    out = output_dir('04_fixed_depth' + ('_quick' if a.quick else ''))
    runs_dir = out / 'logs' / 'runs'
    runs_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out, {'representations': a.reps, 'qubits': a.qubits, 'depths': a.depths, 'encodings': a.encodings,
                       'seeds': a.seeds, 'ansatz': ANSATZ, 'train': train_cfg, 'select_epoch_on': 'validation macro-F1',
                       'simulator': 'default.qubit (noise-free, analytic)', 'data_dir': str(Path(a.data_dir)),
                       'hash_checked': not a.no_hash_check})
    fs = load_features(a.data_dir, expected_sha=None if a.no_hash_check else SPLIT_SHA256)
    y = fs.y
    done = skipped = 0
    for rep in a.reps:
        parts = fs.representation(rep)
        Z = standardize(parts)
        for n in a.qubits:
            pca = PCAAngleMap(n).fit(parts['train'])
            A = {p: pca.transform(X) for p, X in parts.items()}
            for enc in a.encodings:
                X = A if enc == 'pca' else Z
                for d in a.depths:
                    for seed in a.seeds:
                        tag = f'{rep}_n{n}_{enc}_d{d}_seed{seed}'
                        if (runs_dir / f'{tag}.json').exists():
                            skipped += 1
                            continue
                        set_seed(seed)
                        model = FixedDepthVQC(n, d, ansatz=ANSATZ, seed=seed,
                                              in_dim=X['train'].shape[1] if enc == 'learned' else None)
                        t0 = time.perf_counter()
                        hist = fit(model, X['train'], y['train'], seed=seed, select_on_val=True,
                                   val=(X['official_val'], y['official_val'], None, None), **train_cfg)
                        train_s = time.perf_counter() - t0
                        pte, _, t_inf = predict(model, X['test'])
                        m = metric_dict(y['test'], pte)
                        row = {'representation': rep, 'n_qubits': n, 'encoding': enc, 'depth': d, 'seed': seed,
                               'trainable_params': count_params(model),
                               'circuit_params': int(model.q_weights.numel()),
                               **{f'gates_{k}': v for k, v in gate_counts(n, d, ANSATZ).items()},
                               'selected_epoch': hist[-1]['selected_epoch'],
                               'val_macro_f1': hist[-1]['selected_val_macro_f1'],
                               **{f'test_{k}': v for k, v in m.items()},
                               'train_seconds': round(train_s, 1), 'test_inference_seconds': round(t_inf, 2)}
                        if enc == 'pca':
                            row['pca_variance'] = pca.explained_variance
                        pd.DataFrame({'filename': fs.names['test'], 'y_true': y['test'], 'y_pred': pte}).to_csv(
                            out / 'predictions' / f'{tag}.csv', index=False)
                        pd.DataFrame(hist[:-1]).to_csv(out / 'logs' / f'{tag}_history.csv', index=False)
                        (runs_dir / f'{tag}.json').write_text(json.dumps(row, indent=1))
                        done += 1
                        print(f'{tag:42s} test acc {m["accuracy"]:.4f}  val F1 {row["val_macro_f1"]:.4f}  '
                              f'epoch {row["selected_epoch"]:2d}  {train_s / 60:5.1f} min', flush=True)

    rows = [json.loads(p.read_text()) for p in sorted(runs_dir.glob('*.json'))]
    df = pd.DataFrame(rows)
    df.to_csv(out / 'fixed_depth_results.csv', index=False)
    summary = (df.groupby(['representation', 'n_qubits', 'encoding', 'depth'])
                 .agg(test_acc_mean=('test_accuracy', 'mean'), test_acc_sd=('test_accuracy', 'std'),
                      test_f1_mean=('test_macro_f1', 'mean'), val_f1_mean=('val_macro_f1', 'mean'),
                      seeds=('seed', 'count'), trainable_params=('trainable_params', 'first'),
                      cnot_gates=('gates_cnot', 'first'), train_min_mean=('train_seconds', lambda s: s.mean() / 60))
                 .reset_index())
    summary.to_csv(out / 'fixed_depth_summary.csv', index=False)
    print(summary.round(4).to_string(index=False))
    log['runs_this_invocation'] = done
    log['runs_skipped_already_done'] = skipped
    log.save()


if __name__ == '__main__':
    main()
