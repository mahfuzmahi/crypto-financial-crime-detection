import argparse
import pickle
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, confusion_matrix, ConfusionMatrixDisplay)

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR, FIGURES_DIR
from src.graph_data import TRAIN_END, VAL_END, FEATURE_SETS, FEATURE_SET_NAMES
from src.graph_sage import pick_threshold, TEST_PERIODS
from src.predict import load_model, load_graph, predict, FINAL_MODEL, MODEL_DIR

SEEDS = [1, 2, 3]
BASELINES = {
    'Majority (all licit)': DummyClassifier(strategy='most_frequent'),
    'RandomForest': RandomForestClassifier(n_estimators=100, class_weight='balanced', n_jobs=-1),
    'HistGradientBoosting': HistGradientBoostingClassifier(class_weight='balanced'),
}
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'pr_auc', 'f1_35_42', 'f1_43_49',
           'train_f1', 'f1_gap', 'train_time_s', 'infer_ms_per_sample', 'size_mb']

def scores(y, prob, thr, ts=None):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    row = dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
               recall=recall_score(y, pred, zero_division=0),
               f1=f1_score(y, pred, zero_division=0),
               pr_auc=average_precision_score(y, prob), tn=tn, fp=fp, fn=fn, tp=tp)
    if ts is not None:
        for name, (lo, hi) in TEST_PERIODS.items():
            sel = (ts >= lo) & (ts <= hi)
            row[f'f1_{name}'] = f1_score(y[sel], pred[sel], zero_division=0)
    return row, pred

def complexity(m):
    if hasattr(m, 'estimators_'):
        trees = m.estimators_
        return (f"{len(trees)} trees, {sum(t.tree_.node_count for t in trees):,} nodes, "
                f"max depth {max(t.tree_.max_depth for t in trees)}")
    if hasattr(m, 'n_iter_'):
        return f"{m.n_iter_} boosting iterations"
    return 'constant'

def load_tabular(features):
    if features in FEATURE_SETS:
        df = pd.concat([pd.read_csv(PROCESSED_DATA_DIR / 'train_split.csv'),
                        pd.read_csv(PROCESSED_DATA_DIR / 'test_split.csv')], ignore_index=True)
        return df, FEATURE_SETS[features]
    data = torch.load(PROCESSED_DATA_DIR / f'elliptic_graph_{features}.pt', weights_only=False)
    lab = (data.y >= 0).numpy()
    df = pd.DataFrame(data.x.numpy()[lab], columns=data.feature_names)
    df.insert(0, 'txId', data.tx_id.numpy()[lab])
    df.insert(1, 'time_step', data.time_step.numpy()[lab])
    df['label'] = data.y.numpy()[lab]
    return df, list(data.feature_names)

def run_baselines(features):
    df, cols = load_tabular(features)
    ts = df['time_step'].to_numpy()
    split = np.where(ts <= TRAIN_END, 'train', np.where(ts <= VAL_END, 'val', 'test'))
    X = {s: df.loc[split == s, cols] for s in ('train', 'val', 'test')}
    y = {s: df.loc[split == s, 'label'].to_numpy() for s in ('train', 'val', 'test')}
    ts_test = ts[split == 'test']

    rows, preds = [], {}
    for name, template in BASELINES.items():
        for seed in SEEDS:
            m = clone(template).set_params(random_state=seed)
            t0 = time.perf_counter()
            m.fit(X['train'], y['train'])
            train_time = time.perf_counter() - t0

            thr = 0.5 if name.startswith('Majority') else pick_threshold(y['val'], m.predict_proba(X['val'])[:, 1])

            t0 = time.perf_counter()
            p_test = m.predict_proba(X['test'])[:, 1]
            infer_ms = (time.perf_counter() - t0) / len(X['test']) * 1000

            row, pred = scores(y['test'], p_test, thr, ts_test)
            train_pred = (m.predict_proba(X['train'])[:, 1] >= thr).astype(int)
            row.update(model=name, seed=seed, threshold=thr, train_f1=f1_score(y['train'], train_pred, zero_division=0),
                       train_time_s=train_time, infer_ms_per_sample=infer_ms,
                       size_mb=len(pickle.dumps(m)) / 1e6, complexity=complexity(m))
            row['f1_gap'] = row['train_f1'] - row['f1']
            rows.append(row)
            preds[(name, seed)] = pred
            print(f"{name:22s} seed {seed} | F1 {row['f1']:.4f} | PR-AUC {row['pr_auc']:.4f} | thr {thr:.3f}")
    test_ids = df.loc[split == 'test', 'txId'].to_numpy()
    return rows, preds, test_ids, y['test']

def graphsage_runs(features, tag):
    files = sorted(RESULTS_DIR.glob(f'graphsage_metrics_{features}_s*_{tag}.csv'))
    if not files:
        raise SystemExit(f"No results/graphsage_metrics_{features}_s*_{tag}.csv - run the tuned seeds first")
    rows = []
    for f in files:
        r = pd.read_csv(f).iloc[0]
        rows.append(dict(model='GraphSAGE', seed=int(r['seed']), threshold=r['threshold'],
                         accuracy=(r['tn'] + r['tp']) / (r['tn'] + r['fp'] + r['fn'] + r['tp']),
                         **{k: r[k] for k in ['precision', 'recall', 'f1', 'pr_auc', 'tn', 'fp', 'fn', 'tp',
                                              'f1_35_42', 'f1_43_49', 'train_time_s', 'best_val_pr_auc']}))
    return rows

def deployed_graphsage(name):
    model, cfg = load_model(name)
    data = load_graph(cfg)
    predict(model, cfg, data)
    t0 = time.perf_counter()
    df, thr = predict(model, cfg, data)
    infer_total = time.perf_counter() - t0
    df.insert(0, 'txId', pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_features.csv',
                                     header=None, usecols=[0])[0].to_numpy())
    tr = df[(df.period == 'train') & (df.label >= 0)]
    te = df[(df.period == 'test') & (df.label >= 0)]
    n_params = sum(p.numel() for p in model.parameters())
    extra = dict(seed=int(cfg['args']['seed']),
                 train_f1=f1_score(tr.label, tr.flagged.astype(int)),
                 infer_ms_per_sample=infer_total / len(df) * 1000,
                 size_mb = (MODEL_DIR / f'{name}.pt').stat().st_size / 1e6,
                 complexity=f"{len(cfg['hidden_dims'])} SAGE layers {cfg['hidden_dims']}, {n_params:,} params")
    return extra, te.set_index('txId')['flagged'].astype(int)

def mcnemar(y, a, b):
    #Only transactions where 2 models diagree on correctness count
    a_only = int(((a == y) & (b != y)).sum())    
    b_only = int(((b == y) & (a != y)).sum())    
    n = a_only + b_only
    return a_only, b_only, (binomtest(a_only, n, 0.5).pvalue if n else 1.0)

def summarize(runs):
    g = runs.groupby('model', sort=False)
    out = {}
    for c in METRICS:
        if c in runs:
            m, s = g[c].mean(), g[c].std()
            out[c] = pd.Series([f'{a:.4f}' if pd.isna(b) else f'{a:.4f} +/- {b:.4f}' for a, b in zip(m, s)],
                               index=m.index)
    out['complexity'] = g['complexity'].first()
    out['n_runs'] = g.size()
    return pd.DataFrame(out)

def bar_chart(runs, path):
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'pr_auc']
    models = list(runs.model.unique())
    g = runs.groupby('model', sort=False)[metrics]
    mean, std = g.mean(), g.std().fillna(0)
    x, w = np.arange(len(metrics)), 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, m in enumerate(models):
        ax.bar(x - 0.4 + w * (i + 0.5), mean.loc[m], w, yerr=std.loc[m], capsize=3, label=m)
    ax.set_xticks(x, [m.upper() if m == 'pr_auc' else m.capitalize() for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Test Score (mean +/- std, 3 seeds)')
    ax.set_title('Model Comparison on Test (steps 35-49)')
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def cost_scatter(runs, path):
    r = runs[~runs.model.str.startswith('Majority')]
    s = r.groupby('model', sort=False)[['train_time_s', 'f1']].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(s[('train_time_s', 'mean')], s[('f1', 'mean')], yerr=s[('f1', 'std')].fillna(0),
                xerr=s[('train_time_s', 'std')].fillna(0), fmt='o', capsize=3)
    for m in s.index:
        ax.annotate(m, (s.loc[m, ('train_time_s', 'mean')], s.loc[m, ('f1', 'mean')]),
                    textcoords='offset points', xytext=(6, 6), fontsize=8)
    ax.set_xscale('log')
    ax.set_xlabel('Training Time (s, log scale)')
    ax.set_ylabel('Test F1 (illicit)')
    ax.set_title('Performance vs. Computational Cost')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def confusion_grid(y, preds, path):
    fig, axes = plt.subplots(1, len(preds), figsize=(4 * len(preds), 3.6))
    for ax, (name, pred) in zip(np.atleast_1d(axes), preds.items()):
        ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=['licit', 'illicit'],
                                                ax=ax, colorbar=False, values_format=',')
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features', choices=FEATURE_SET_NAMES, default='all')
    p.add_argument('--tag', default='tuned')
    args = p.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    base_rows, base_preds, test_ids, y_test = run_baselines(args.features)
    gs_rows = graphsage_runs(args.features, args.tag)
    if args.features == 'all':
        gs_name = FINAL_MODEL
    else:
        gs = pd.DataFrame(gs_rows)
        best = int(gs.loc[gs['best_val_pr_auc'].idxmax(), 'seed'])
        gs_name = f'graphsage_{args.features}_s{best}_{args.tag}'
    print(f"GraphSAGE model used for McNemar / Confusion Matrices: {gs_name}")
    extra, gs_flags = deployed_graphsage(gs_name)
    for r in gs_rows:
        if r['seed'] == extra['seed']:
            r.update(extra)
            r['f1_gap'] = r['train_f1'] - r['f1']

    runs = pd.DataFrame(base_rows + gs_rows)
    runs.to_csv(RESULTS_DIR / f'model_comparison_runs_{args.features}.csv', index=False)
    summary = summarize(runs)
    summary.to_csv(RESULTS_DIR / f'model_comparison_summary_{args.features}.csv', encoding='utf-8-sig')
    print('\n', summary.to_string())

    #McNemar: deployed GraphSAGE vs each baseline same seed, same test
    gs_pred = gs_flags.reindex(test_ids).to_numpy()
    assert not np.isnan(gs_pred).any(), "GraphSAGE and tabular test sets don't line up"
    tests = []
    for name in BASELINES:
        if name.startswith('Majority'):
            continue
        g_only, b_only, pval = mcnemar(y_test, gs_pred, base_preds[(name, extra['seed'])])
        tests.append(dict(model_a='GraphSAGE', model_b=name, seed=extra['seed'],
                          a_right_b_wrong=g_only, b_right_a_wrong=b_only, p_value=pval,
                          significant_at_0_05=pval < 0.05))
    tests = pd.DataFrame(tests)
    tests.to_csv(RESULTS_DIR / f'model_comparison_mcnemar_{args.features}.csv', index=False)
    print('\nMcNemar (exact):\n', tests.to_string(index=False))

    bar_chart(runs, FIGURES_DIR / f'16_Model_Comparison_{args.features}.png')
    cost_scatter(runs, FIGURES_DIR / f'17_Performance_vs_Cost_{args.features}.png')
    cm_preds = {f'{n} (seed {extra["seed"]})' : base_preds[(n, extra['seed'])] for n in BASELINES}
    cm_preds[f'GraphSAGE (seed {extra["seed"]}, deployed)'] = gs_pred
    confusion_grid(y_test, cm_preds, FIGURES_DIR / f'18_Confusion_Matrices_{args.features}.png')
    print(f"\nSaved tables to {RESULTS_DIR} and figures 16-18 to {FIGURES_DIR}")

if __name__ == "__main__":
    main()
