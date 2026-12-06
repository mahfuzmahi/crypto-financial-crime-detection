#Interpretability: IG (GraphSAGE), Permutation Importance + SHAP (RF), Agreement with A3
#Run: python -m src.explain


import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from torch_geometric.utils import k_hop_subgraph

from sklearn.pipeline import make_pipeline
from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR, FIGURES_DIR
from src.graph_data import TRAIN_END, VAL_END, FEATURE_SETS
from src.predict import load_graph, load_model, predict, FINAL_MODEL
from src.compare_models import load_tabular

ALL = FEATURE_SETS['all']
FEATS = ALL
LOCAL = set(FEATURE_SETS['local'])
SELECTION_DIR = PROCESSED_DATA_DIR / 'aligned' / 'selection'
TOP = 20
METHODS = {'GraphSAGE IG (TP)': 'ig_tp_abs', 'GraphSAGE IG (FP)': 'ig_fp_abs', 'RF Impurity': 'rf_impurity',
           'RF Permutation': 'rf_perm_mean', 'RF SHAP': 'rf_shap'}

class WithFeaturePipeline(torch.nn.Module):
    #Scaled original features -> PCA + kept columns
    def __init__(self, model, pipe):
        super().__init__()
        self.model = model
        pos = {c: i for i, c in enumerate(ALL)}
        self.blocks = []
        for name, trans, cols in pipe.named_steps['reduce'].transformers_:
            if name == 'remainder' or trans == 'drop':
                continue
            idx = torch.tensor([pos[c] for c in cols])
            if name == 'pca':
                self.blocks.append((idx, torch.tensor(trans.components_, dtype=torch.float32),
                                    torch.tensor(trans.mean_, dtype=torch.float32)))
            else:
                self.blocks.append((idx, None, None))
    def forward(self, z, edge_index):
        #rebuilds model's 68 inputs from 165 scaled originals
        #correlated cols centered and projected onto PCA components
        parts = [z[:, i] if W is None else (z[:, i] - mu) @ W.T for i, W, mu in self.blocks] 
        return self.model(torch.cat(parts, 1), edge_index)

def margin_sum(model, x, edge_index, targets):
    out = model(x, edge_index)
    return (out[targets, 1] - out[targets, 0]).sum()

def rf_shap(rf, X_test, path, n=500, seed=3):
    import shap
    sample = X_test.sample(min(n, len(X_test)), random_state=seed)
    sv = shap.TreeExplainer(rf).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    shap.summary_plot(sv, sample, max_display=15, show=False)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return pd.Series(np.abs(sv).mean(0), index=sample.columns, name='rf_shap')

def integrated_gradients(model, x, edge_index, targets, steps):
    #Baseline = all-zero features
    #Returns attributions for EVERY node's features
    total = torch.zeros_like(x)
    for a in torch.linspace(1 / steps, 1, steps):
        xa = (a * x).detach().requires_grad_(True)
        total += torch.autograd.grad(margin_sum(model, xa, edge_index, targets), xa)[0]
    attr = x * total / steps
    with torch.no_grad():
        gap = (margin_sum(model, x, edge_index, targets) - margin_sum(model, torch.zeros_like(x), edge_index, targets)).item()
    print(f" Completeness Check: sum(attr) {attr.sum().item():.1f} vs f(x) - f(0) {gap:.1f}")
    return attr

def explain_graphsage(model, x, edge_index, groups, steps):
    cols, shares = {}, []
    for name, nodes in groups.items():
        print(f"Integrated Gradients for {len(nodes)} {name} nodes ({steps} steps)...")
        targets = torch.as_tensor(nodes, dtype=torch.long)
        attr = integrated_gradients(model, x, edge_index, targets, steps)
        own_abs = attr[targets].abs().sum().item()
        shares.append(dict(group=name, n_nodes=len(nodes), own_feature_share=own_abs / attr.abs().sum().item()))
        cols[f'ig_{name}_signed'] = (attr.sum(0) / len(nodes)).numpy()
        cols[f'ig_{name}_abs'] = (attr.abs().sum(0) / len(nodes)).numpy()
    shares = pd.DataFrame(shares)
    shares['neighbor_feature_share'] = 1 - shares['own_feature_share']
    return pd.DataFrame(cols, index=FEATS), shares

def explain_rf(seed, fs, pipe=None):
    df, cols = load_tabular(fs)
    tr = df[df.time_step <= TRAIN_END]
    va = df[(df.time_step > TRAIN_END) & (df.time_step <= VAL_END)]
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=seed, n_jobs=-1)
    rf.fit(tr[cols], tr.label)
    print("Permutation Importance on Validation (PR-AUC, 5 Repeats)...")
    if pipe is None:
        perm = permutation_importance(rf, va[cols], va.label, scoring='average_precision',
                                      n_repeats=5, random_state=seed, n_jobs=-1)
        out = pd.DataFrame(dict(rf_impurity=rf.feature_importances_, rf_perm_mean=perm.importances_mean,
                                rf_perm_std=perm.importances_std), index=cols)
        return out, rf, va[cols], None
    raw, _ = load_tabular('all')
    va_raw = raw[(raw.time_step > TRAIN_END) & (raw.time_step <= VAL_END)]
    perm = permutation_importance(make_pipeline(pipe, rf), va_raw[ALL], va_raw.label, scoring='average_precision',
                                  n_repeats=5, random_state=seed, n_jobs=-1)
    out = pd.DataFrame(dict(rf_perm_mean=perm.importances_mean, rf_perm_std=perm.importances_std), index=ALL)
    comp = pd.DataFrame(dict(rf_impurity=rf.feature_importances_), index=cols)
    return out, rf, va[cols], comp

def top(series):
    return set(series.sort_values(ascending=False).index[:TOP])

def available(imp):
    return {label: col for label, col in METHODS.items() if col in imp and imp[col].notna().any()}

def agreement(imp, skip=None):
    lists = {label: top(imp[col]) for label, col in available(imp).items()}
    for m in ['filter', 'wrapper', 'embedded']:
        f = SELECTION_DIR / f'{m}_features.csv'
        if f.exists() and m != skip:
            lists[f'A3 {m}'] = set(pd.read_csv(f)['feature']) & set(FEATS)
    names = list(lists)
    overlap = pd.DataFrame([[len(lists[a] & lists[b]) for b in names] for a in names], index=names, columns=names)
    votes = pd.Series({f: sum(f in s for s in lists.values()) for f in FEATS}, name='n_lists')
    return overlap, votes.sort_values(ascending=False)

def group_shares(imp):
    is_local = imp.index.isin(LOCAL)
    rows = []
    for label, col in available(imp).items():
        v = imp[col].clip(lower=0)
        rows.append(dict(method=label, local_feat_1_93=v[is_local].sum() / v.sum(),
                         aggregate_feat_94_165=v[~is_local].sum() / v.sum()))
    return pd.DataFrame(rows)

def gnn_examples(model, x, data, groups, tx_ids, n, seed, sfx=''):
    from torch_geometric.explain import Explainer, GNNExplainer
    explainer = Explainer(model=model, algorithm=GNNExplainer(epochs=500), explanation_type='model',
                          node_mask_type='common_attributes', edge_mask_type='object',
                          model_config=dict(mode='multiclass_classification', task_level='node', return_type='raw'))
    rows = []
    for kind, nodes in groups.items():
        for idx in nodes[:n]:
            idx = int(idx)
            subset, sub_ei, mapping, _ = k_hop_subgraph(idx, 3, data.edge_index, relabel_nodes=True,
                                                        num_nodes=data.num_nodes)
            torch.manual_seed(seed)
            exp = explainer(x[subset], sub_ei, index=int(mapping[0]))
            feat_mask = exp.node_mask.sum(0)
            rows.append(dict(kind=kind, txId=int(tx_ids[idx]), time_step=int(data.time_step[idx]),
                             degree=int((data.edge_index[0] == idx).sum()),
                             subgraph_nodes=len(subset), subgraph_edges=int(sub_ei.size(1)),
                             important_edges=int((exp.edge_mask > 0.5).sum()),
                             top_features=', '.join(FEATS[i] for i in feat_mask.argsort(descending=True)[:5].tolist())))
            exp.visualize_feature_importance(str(FIGURES_DIR / f'23_GNNExplainer{sfx}_{kind}_{rows[-1]["txId"]}.png'),
                                         top_k=10, feat_labels=FEATS)
            print(f"GNNExplainer {kind} txId {rows[-1]['txId']}: {rows[-1]['top_features']}")
    return pd.DataFrame(rows)

def plot_ig(imp, path, k=15):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, g, title in [(axes[0], 'tp', 'True positives'), (axes[1], 'fp', 'False positives')]:
        s = imp[f'ig_{g}_signed'].reindex(imp[f'ig_{g}_abs'].sort_values(ascending=False).index[:k])[::-1]
        ax.barh(s.index, s.values, color=['tab:red' if v > 0 else 'tab:blue' for v in s.values])
        ax.axvline(0, c='grey', lw=0.8)
        ax.set_title(f'{title}: top {k} features')
        ax.set_xlabel('Mean IG attribution (red = towards illicit)')
    fig.suptitle('GraphSAGE Integrated Gradients on Test Transactions Flagged Illicit')
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_rf(imp, path, k=15):
    s = imp.sort_values('rf_perm_mean', ascending=False).head(k)[::-1]
    fig, ax = plt.subplots(figsize=(6,5))
    ax.barh(s.index, s.rf_perm_mean, xerr=s.rf_perm_std, capsize=2)
    ax.set_xlabel('Drop in Validation PR-AUC When Shuffled')
    ax.set_title(f'Random Forest Permutation Importance (top {k})')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_groups(groups, shares, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    g = groups.set_index('method')
    g.plot.barh(stacked=True, ax=axes[0], color=['tab:orange', 'tab:purple'])
    axes[0].set_title('Importance From Local vs. Aggregate Feature Columns')
    axes[0].set_xlabel('Share of Total Importance')
    axes[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2)
    s = shares.set_index('group')[['own_feature_share', 'neighbor_feature_share']]
    s.index = [i.upper() for i in s.index]
    s.plot.barh(stacked=True, ax=axes[1], color=['tab:green', 'tab:grey'])
    axes[1].set_title("GraphSAGE: Transaction's Own Features vs. Neighbors")
    axes[1].set_xlabel("Share of |IG Attribution|")
    axes[1].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_overlap(overlap, path):
    fig, ax = plt.subplots(figsize=(7,6))
    im = ax.imshow(overlap.values, cmap='Blues', vmin=0, vmax=TOP)
    ax.set_xticks(range(len(overlap)), overlap.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(overlap)), overlap.index)
    for i in range(len(overlap)):
        for j in range(len(overlap)):
            v = overlap.iat[i, j]
            ax.text(j, i, v, ha='center', va='center', color='white' if v > TOP / 2 else 'black')
    ax.set_title(f"Shared Features Between Top-{TOP} Lists")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def main():
    global FEATS, TOP
    p = argparse.ArgumentParser()
    p.add_argument('--n-nodes', type=int, default=300) #Flagged test nodes explained per group
    p.add_argument('--steps', type=int, default=32) #Integrated Gradient Path 
    p.add_argument('--examples', type=int, default=2) #GNNExplainer examples per group
    p.add_argument('--seed', type=int, default=3)
    p.add_argument('--model', default=FINAL_MODEL)
    p.add_argument('--top', type=int, default=20)
    args = p.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    TOP = args.top
    model, cfg = load_model(args.model)
    fs = cfg['args']['features']
    sfx = '' if fs == 'all' else f'_{fs}'
    data = load_graph(cfg)
    df, _ = predict(model, cfg, data)
    te = df[(df.period == 'test') & (df.label >= 0) & df.flagged]
    rng = np.random.default_rng(args.seed)
    groups = {g: rng.permutation(te.index[te.label == lab].to_numpy())[:args.n_nodes]
              for g, lab in [('tp', 1), ('fp', 0)]}
    print(f"Flagged Test Transactions: {(te.label == 1).sum()} TP, {(te.label == 0).sum()} FP")

    if fs == 'pca':
        scl = '' if cfg['args']['scaler'] == 'quantile' else f"_{cfg['args']['scaler']}"
        pipe = joblib.load(PROCESSED_DATA_DIR / f'feature_pipeline_pca{scl}.joblib')
        raw = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_features.csv', header=None)
        raw.columns = ['txId', 'time_step'] + ALL
        x = torch.tensor(pipe.named_steps['scale'].transform(raw[ALL]).to_numpy(), dtype=torch.float32)
        ig_model = WithFeaturePipeline(model, pipe).eval()
        with torch.no_grad():
            assert torch.allclose(ig_model(x, data.edge_index), model(data.x, data.edge_index), atol=1e-4)
        FEATS = ALL
    else:
        pipe, x, ig_model = None, data.x, model
        FEATS = FEATURE_SETS[fs]

    ig, shares = explain_graphsage(ig_model, x, data.edge_index, groups, args.steps)
    rf_imp, rf, va, comp = explain_rf(args.seed, fs, pipe)
    shap_vals = rf_shap(rf, va, FIGURES_DIR / f'24_RF_SHAP{sfx}.png', seed=args.seed)
    if comp is None:
        rf_imp['rf_shap'] = shap_vals
    else:
        comp['rf_shap'] = shap_vals
        comp.sort_values('rf_shap', ascending=False).to_csv(RESULTS_DIR / f'interpret_rf_components{sfx}.csv')

    imp = ig.join(rf_imp)
    imp.index.name = 'feature'
    imp['group'] = np.where(imp.index.isin(LOCAL), 'local', 'aggregate')
    overlap, votes = agreement(imp, skip=fs)
    imp = imp.join(votes)
    grp = group_shares(imp)

    imp.sort_values('ig_tp_abs', ascending=False).to_csv(RESULTS_DIR / f'interpret_feature_importance{sfx}.csv')
    overlap.to_csv(RESULTS_DIR / f'interpret_top{TOP}_overlap{sfx}.csv')
    grp.to_csv(RESULTS_DIR / f'interpret_group_shares{sfx}.csv', index=False)
    shares.to_csv(RESULTS_DIR / f'interpret_own_vs_neighbor{sfx}.csv', index=False)

    plot_ig(imp, FIGURES_DIR / f'19_GraphSAGE_IG_TP_vs_FP{sfx}.png')
    plot_rf(imp, FIGURES_DIR / f'20_RF_Permutation_Importance{sfx}.png')
    plot_groups(grp, shares, FIGURES_DIR / f'21_Feature_Group_Shares{sfx}.png')
    plot_overlap(overlap, FIGURES_DIR / f'22_Top{TOP}_Overlap{sfx}.png')

    if args.examples:
        tx_ids = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_features.csv', header=None, usecols=[0])[0].to_numpy()
        ex = gnn_examples(ig_model, x, data, groups, tx_ids, args.examples, args.seed, sfx)
        ex.to_csv(RESULTS_DIR / f'interpret_gnn_explainer_examples{sfx}.csv', index=False)

    pd.set_option('display.width', 200)
    print("\nOwn Neighbor Features (GraphSAGE):\n", shares.round(3).to_string(index=False))
    print("\nLocal vs Aggregate Columns:\n", grp.round(3).to_string(index=False))
    print(f"\nTop-{TOP} Overlap:\n", overlap.to_string())
    print("\nFeatures In The Most Lists:\n", votes.head(10).to_string())
    print(f"\nSaved results/interpret_*.csv and figures 19-24 to {FIGURES_DIR}")

if __name__ == "__main__":
    main()

