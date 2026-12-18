"""Experiment 05: Garg-style adaptive-depth VQC (noise-unaware reference for RQ1-RQ3).

Ring ansatz on n qubits with D_max layers; a controller picks one depth per image with a
straight-through Gumbel-Softmax (tau = 1); loss = cross-entropy + lambda * E[d] (uniform per-layer
penalty, as in Garg et al., 2026). Circuit input: the same train-fitted PCA angle map as
experiments 03-04 (fused EAMSC-BS + SimCLR features by default).

Controller inputs compared (research plan, experiment 05):
  input      the circuit's own compressed angles (closest to Garg et al., who route on the
             features that feed the circuit)
  simclr512  standardised SimCLR embedding (an opaque learned representation)
  eamsc51    standardised EAMSC-BS geometric descriptors (preview of experiment 07)
  random     uniform random depth per image (ablation; lambda has no effect, run once)
lambda in {0, 0.01, 0.05, 0.1, 0.2}; seeds 0-4; 25 epochs, epoch chosen on validation macro-F1.

Recorded per run: test metrics, chosen depth per test image, mean depth and mean executed CNOTs
on validation and test, per-class mean test depth. ``operating_points.csv`` applies the protocol's
rule to each controller: lambda with the best mean validation macro-F1 among those whose mean
validation CNOT count is within the budget of a fixed depth-2 circuit. These are noise-free
operating points; the protocol's final comparisons use calibrated noise (experiment 09).

Simulation uses the exact torch ring simulator (fastsim.py), verified against PennyLane.
The run is resumable: finished runs (logs/runs/<tag>.json) are skipped.

Usage:
  python experiments/05_garg_adaptive.py
  python experiments/05_garg_adaptive.py --controllers input random     # subset
  python experiments/05_garg_adaptive.py --quick                         # smoke test
"""
import argparse
import json
import time
from pathlib import Path

from _common import DATA_DIR, RunLog, output_dir

import numpy as np
import pandas as pd

from metaldefectqml.circuits import gate_counts
from metaldefectqml.compress import PCAAngleMap, standardize
from metaldefectqml.data import CLASS_NAMES, SPLIT_SHA256, load_features
from metaldefectqml.models import AdaptiveDepthVQC, count_params
from metaldefectqml.stats import metric_dict
from metaldefectqml.train import fit, predict, set_seed

TRAIN = dict(epochs=25, batch_size=16, lr=0.02)
CONTROLLERS = ['input', 'simclr512', 'eamsc51', 'random']
LAMBDAS = [0.0, 0.01, 0.05, 0.1, 0.2]
BUDGET_DEPTH = 2          # protocol section 7: mean executed CNOTs <= fixed depth-2 circuit


def cnots(n, depths):
    return np.asarray(depths) * gate_counts(n, 1, 'ring')['cnot']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rep', default='fusion563')
    ap.add_argument('--qubits', type=int, default=6)
    ap.add_argument('--max-depth', type=int, default=4)
    ap.add_argument('--controllers', nargs='+', default=CONTROLLERS, choices=CONTROLLERS)
    ap.add_argument('--lambdas', type=float, nargs='+', default=LAMBDAS)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=TRAIN['epochs'])
    ap.add_argument('--tau', type=float, default=1.0)
    ap.add_argument('--data-dir', default=str(DATA_DIR))
    ap.add_argument('--no-hash-check', action='store_true', help='only for synthetic test data')
    ap.add_argument('--quick', action='store_true', help='2 controllers, lambda 0.05, seed 0, 2 epochs')
    a = ap.parse_args()
    if a.quick:
        a.controllers, a.lambdas, a.seeds, a.epochs = ['input', 'random'], [0.05], [0], 2
    n, D = a.qubits, a.max_depth
    train_cfg = {**TRAIN, 'epochs': a.epochs}
    out = output_dir('05_garg_adaptive' + ('_quick' if a.quick else ''))
    runs_dir = out / 'logs' / 'runs'
    runs_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out, {'representation': a.rep, 'n_qubits': n, 'max_depth': D, 'controllers': a.controllers,
                       'lambdas': a.lambdas, 'seeds': a.seeds, 'tau': a.tau, 'penalty': 'lambda * E[d] (uniform)',
                       'circuit_input': 'PCAAngleMap [0, pi]', 'ansatz': 'ring', 'train': train_cfg,
                       'select_epoch_on': 'validation macro-F1', 'simulator': 'fastsim.RingSimulator (exact, noise-free)',
                       'budget_rule': f'mean validation CNOTs <= fixed depth {BUDGET_DEPTH}',
                       'data_dir': str(Path(a.data_dir)), 'hash_checked': not a.no_hash_check})
    fs = load_features(a.data_dir, expected_sha=None if a.no_hash_check else SPLIT_SHA256)
    y = fs.y
    parts = fs.representation(a.rep)
    pca = PCAAngleMap(n).fit(parts['train'])
    A = {p: pca.transform(X) for p, X in parts.items()}
    CTRL = {'input': A, 'simclr512': standardize(fs.representation('simclr512')),
            'eamsc51': standardize(fs.representation('eamsc51'))}
    done = skipped = 0
    for ctrl in a.controllers:
        lambdas = [0.0] if ctrl == 'random' else a.lambdas
        for lam in lambdas:
            for seed in a.seeds:
                tag = f'{a.rep}_n{n}_D{D}_{ctrl}_lam{lam:g}_seed{seed}'
                if (runs_dir / f'{tag}.json').exists():
                    skipped += 1
                    continue
                C = CTRL.get(ctrl)
                set_seed(seed)
                model = AdaptiveDepthVQC(n, max_depth=D, seed=seed, tau=a.tau, simulator='fast',
                                         routing='random' if ctrl == 'random' else 'learned',
                                         controller_dim=None if C is None else C['train'].shape[1])
                ctr = (lambda p: None) if C is None else (lambda p: C[p])
                t0 = time.perf_counter()
                hist = fit(model, A['train'], y['train'], CTRL=ctr('train'), depth_penalty=lam, seed=seed,
                           select_on_val=True, val=(A['official_val'], y['official_val'], None, ctr('official_val')),
                           **train_cfg)
                train_s = time.perf_counter() - t0
                pva, dva, _ = predict(model, A['official_val'], None, ctr('official_val'))
                pte, dte, t_inf = predict(model, A['test'], None, ctr('test'))
                m = metric_dict(y['test'], pte)
                row = {'representation': a.rep, 'n_qubits': n, 'max_depth': D, 'controller': ctrl, 'lambda': lam,
                       'seed': seed, 'trainable_params': count_params(model),
                       'selected_epoch': hist[-1]['selected_epoch'], 'val_macro_f1': hist[-1]['selected_val_macro_f1'],
                       'val_mean_depth': float(dva.mean()), 'val_mean_cnot': float(cnots(n, dva).mean()),
                       **{f'test_{k}': v for k, v in m.items()},
                       'test_mean_depth': float(dte.mean()), 'test_mean_cnot': float(cnots(n, dte).mean()),
                       **{f'test_frac_depth{d}': float((dte == d).mean()) for d in range(1, D + 1)},
                       **{f'test_depth_{c}': float(dte[y['test'] == i].mean()) for i, c in enumerate(CLASS_NAMES)},
                       'train_seconds': round(train_s, 1), 'test_inference_seconds': round(t_inf, 2)}
                pd.DataFrame({'filename': fs.names['test'], 'y_true': y['test'], 'y_pred': pte, 'depth': dte}).to_csv(
                    out / 'predictions' / f'{tag}.csv', index=False)
                pd.DataFrame(hist[:-1]).to_csv(out / 'logs' / f'{tag}_history.csv', index=False)
                (runs_dir / f'{tag}.json').write_text(json.dumps(row, indent=1))
                done += 1
                print(f'{tag:46s} test acc {m["accuracy"]:.4f}  mean depth {row["test_mean_depth"]:.2f}  '
                      f'val F1 {row["val_macro_f1"]:.4f}  {train_s / 60:4.1f} min', flush=True)

    df = pd.DataFrame([json.loads(p.read_text()) for p in sorted(runs_dir.glob('*.json'))])
    df.to_csv(out / 'adaptive_results.csv', index=False)
    summary = (df.groupby(['controller', 'lambda'])
                 .agg(test_acc_mean=('test_accuracy', 'mean'), test_acc_sd=('test_accuracy', 'std'),
                      test_f1_mean=('test_macro_f1', 'mean'), val_f1_mean=('val_macro_f1', 'mean'),
                      test_depth_mean=('test_mean_depth', 'mean'), test_cnot_mean=('test_mean_cnot', 'mean'),
                      val_cnot_mean=('val_mean_cnot', 'mean'), seeds=('seed', 'count'))
                 .reset_index())
    summary.to_csv(out / 'adaptive_summary.csv', index=False)
    budget = float(cnots(n, [BUDGET_DEPTH])[0])
    ops = []
    for ctrl, g in summary.groupby('controller'):
        ok = g[g['val_cnot_mean'] <= budget + 1e-9]
        if len(ok):
            ops.append({**ok.loc[ok['val_f1_mean'].idxmax()].to_dict(), 'cnot_budget': budget, 'within_budget': True})
        else:
            ops.append({**g.loc[g['val_cnot_mean'].idxmin()].to_dict(), 'cnot_budget': budget, 'within_budget': False})
    pd.DataFrame(ops).to_csv(out / 'operating_points.csv', index=False)
    print(summary.round(4).to_string(index=False))
    print('\nOperating points (noise-free; budget = fixed depth-2 CNOTs):')
    print(pd.DataFrame(ops)[['controller', 'lambda', 'val_f1_mean', 'test_acc_mean', 'test_cnot_mean', 'within_budget']]
          .round(4).to_string(index=False))
    log['runs_this_invocation'] = done
    log['runs_skipped_already_done'] = skipped
    log.save()


if __name__ == '__main__':
    main()
