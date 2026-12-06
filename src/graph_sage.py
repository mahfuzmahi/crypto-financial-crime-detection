import argparse
import json
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_geometric.nn import SAGEConv
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, confusion_matrix, precision_recall_curve

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR, FIGURES_DIR, SEED
from src.calibration import calibrate_and_evaluate, reliability_plot
from src.graph_data import FEATURE_SET_NAMES

#test split sub-periods: before and after the dark market shutdown at step 43
TEST_PERIODS = {'35_42': (35, 42), '43_49': (43, 49)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden_dims, dropout, norm='batch', aggr='mean'):
        super().__init__()
        dims = [in_dim] + hidden_dims
        #aggr='mean': node combines own features with average of neighbors, 'max': with element-wise max
        self.convs = nn.ModuleList(SAGEConv(a, b, aggr=aggr) for a, b in zip(dims, dims[1:]))
        make_norm = {'batch': nn.BatchNorm1d, 'layer': nn.LayerNorm, 'none': nn.Identity}[norm]
        self.norms = nn.ModuleList(make_norm(d) for d in hidden_dims)
        self.head = nn.Linear(hidden_dims[-1], 2)
        self.dropout = dropout

    def embed(self, x, edge_index):
        for conv, norm in zip(self.convs, self.norms):
            x = F.dropout(F.relu(norm(conv(x, edge_index))), self.dropout, self.training)
        return x

    def forward(self, x, edge_index):
        return self.head(self.embed(x, edge_index))

#Threshold based metrics for the illicit class, PR-AUC is threshold-free
def metrics(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return dict(precision=precision_score(y_true, pred, zero_division=0),
                recall=recall_score(y_true, pred, zero_division=0),
                f1=f1_score(y_true, pred, zero_division=0),
                pr_auc=average_precision_score(y_true, prob))

def pick_threshold(y_val, p_val):
    P, R, T = precision_recall_curve(y_val, p_val)
    #Drop the last P/R point which has no threshold
    f1 = 2 * P[:-1] * R[:-1] / (P[:-1] + R[:-1] + 1e-12)
    return float(T[f1.argmax()])

#No gradients during evaluation
@torch.no_grad()
def evaluate(model, data, mask, loss_fn):
    #Eval mode turns off dropout, uses BatchNorm running stats
    model.eval()
    out = model(data.x, data.edge_index)
    loss = loss_fn(out[mask], data.y[mask]).item()
    prob = out[mask].softmax(-1)[:, 1].cpu().numpy()
    return loss, prob, data.y[mask].cpu().numpy()

#Logit margin z_illicit - z_licit, sigmoid(margin) equals the softmax illicit probability
@torch.no_grad()
def margins(model, data, mask):
    model.eval()
    out = model(data.x, data.edge_index)[mask]
    return (out[:, 1] - out[:, 0]).cpu().numpy(), data.y[mask].cpu().numpy()

def train(args, on_epoch=None, verbose=True):
    #Trains on steps 1-29, early stops on val (30-34) PR-AUC, never looks at test
    #on_epoch(epoch, best_val_pr_auc) is called every epoch (used by tune.py for pruning)
    set_seed(args.seed)
    fs = args.features
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #weights_only=False needed to load PyG Data object
    suffix = '' if args.scaler == 'quantile' else f'_{args.scaler}'
    data = torch.load(PROCESSED_DATA_DIR / f'elliptic_graph_{fs}{suffix}.pt', weights_only=False).to(device)

    #Experimenting with clipping data
    if args.clip is not None:
        data.x = data.x.clamp(-args.clip, args.clip)
    if args.no_edges:
        #no neighbors: every SAGECConv reduces to a per node linear layer
        data.edge_index = torch.empty(2, 0, dtype=torch.long, device=device)
    if args.no_class_weights:
        loss_fn = nn.CrossEntropyLoss()
    else:
        counts = torch.bincount(data.y[data.train_mask], minlength=2).float()
        loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (2 * counts)).to(device))
    #hidden sizes halve per layer
    hidden_dims = [max(args.hidden // 2 ** i, 1) for i in range(args.layers)]
    model = GraphSAGE(data.num_features, hidden_dims, args.dropout, norm=args.norm, aggr=args.aggr).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    history, best_auc, best_state, best_epoch, wait = [], -1, None, 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        #full batch, whole graph each step, loss uses training nodes only
        out = model(data.x, data.edge_index)
        loss = loss_fn(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        val_loss, val_prob, val_y = evaluate(model, data, data.val_mask, loss_fn)
        m = metrics(val_y, val_prob)
        history.append(dict(epoch=epoch, train_loss=loss.item(), val_loss=val_loss,
                            val_f1=m['f1'], val_pr_auc=m['pr_auc']))
        if verbose and epoch % 10 == 0:
            print(f"ep {epoch: 3d} | train {loss.item():.4f} | val {val_loss:.4f} | F1 {m['f1']:.4f} | PR-AUC {m['pr_auc']:.4f}")

        #early stopping on val PR-AUC, keep best weights
        if m['pr_auc'] > best_auc:
            best_auc, best_epoch, wait = m['pr_auc'], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if on_epoch is not None:
            on_epoch(epoch, float(best_auc))
        if wait >= args.patience:
            if verbose:
                print(f"Early stop at epoch {epoch}, best epoch {best_epoch} (val PR-AUC {best_auc:.4f})")
            break
    train_time = time.time() - t0

    #Restore best epoch
    model.load_state_dict(best_state)
    return dict(model=model, data=data, loss_fn=loss_fn, history=pd.DataFrame(history),
                best_val_pr_auc=float(best_auc), best_epoch=best_epoch, stopped_epoch=epoch,
                train_time=train_time, device=device, hidden_dims=hidden_dims)

def main(args):
    r = train(args)
    model, data, loss_fn, device = r['model'], r['data'], r['loss_fn'], r['device']
    best_epoch, epoch, train_time = r['best_epoch'], r['stopped_epoch'], r['train_time']
    fs = args.features

    run = f"{fs}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    hist = r['history']
    hist.to_csv(RESULTS_DIR / f'graphsage_history_{run}.csv', index=False)

    #Validation only: used during development so the test set is never seen
    if args.val_only:
        print(f"\nVAL ONLY ({run}) best val PR-AUC {r['best_val_pr_auc']:.4f} at epoch {best_epoch} | "
              f"Stopped Epoch {epoch} | Train Time {train_time:.1f}s")
        return model, data

    #Pick threshold on val, eval test once
    _, val_prob, val_y = evaluate(model, data, data.val_mask, loss_fn)
    thr = pick_threshold(val_y, val_prob)
    _, test_prob, test_y = evaluate(model, data, data.test_mask, loss_fn)
    test_m = metrics(test_y, test_prob, thr)
    pred = (test_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_y, pred).ravel()

    #Same model and threshold, split into before/after the step 43 shutdown
    ts = data.time_step[data.test_mask].cpu().numpy()
    period_m = {}
    for name, (lo, hi) in TEST_PERIODS.items():
        sel = (ts >= lo) & (ts <= hi)
        period_m.update({f'{k}_{name}': v for k, v in metrics(test_y[sel], test_prob[sel], thr).items()})

    print(f"Threshold (val-F1-Optimal): {thr:.3f}")
    print(f"\nTEST ({fs}{' ' + args.tag if args.tag else ''}) " + " | ".join(f"{k} {v:.4f}" for k, v in test_m.items()))
    print(f"Confusion Matrix [TN FP / FN TP]:\n[[{tn} {fp}]\n [{fn} {tp}]]")
    for name in TEST_PERIODS:
        print(f"  steps {name.replace('_', '-')}: " + " | ".join(
            f"{k} {period_m[f'{k}_{name}']:.4f}" for k in ['precision', 'recall', 'f1', 'pr_auc']))
    print(f"Device {device} | Train Time {train_time:.1f}s | Stopped Epoch {epoch} | Best Epoch {best_epoch}")

    #one row per run with metrics, threshold, seed, and hyperparams
    pd.DataFrame([dict(model='GraphSAGE', **test_m, threshold=thr, tn=tn, fp=fp, fn=fn,
                       tp=tp, best_epoch=best_epoch, stopped_epoch=epoch,
                       best_val_pr_auc=r['best_val_pr_auc'], **period_m,
                       train_time_s=train_time, device=str(device), **vars(args)),]
                       ).to_csv(RESULTS_DIR / f'graphsage_metrics_{run}.csv', index=False)

    #Calibration: fitted on val margins only, applied to test in the same single evaluation
    calibration = None
    if not args.no_calibration:
        val_marg, _ = margins(model, data, data.val_mask)
        test_marg, _ = margins(model, data, data.test_mask)
        cal_df, chosen, fitted, test_probs = calibrate_and_evaluate(val_marg, val_y, test_marg, test_y, args.seed)
        cal_df.insert(0, 'run', run)
        cal_df.to_csv(RESULTS_DIR / f'graphsage_calibration_{run}.csv', index=False)
        reliability_plot(test_y, test_probs, FIGURES_DIR / f'14_GraphSAGE_Reliability_{run}.png',
                         f'GraphSAGE reliability on test ({run})')
        cols = ['method', 'test_brier', 'test_ece', 'val_threshold', 'f1_at_val_thr', 'f1_at_0.5']
        print(f"\nCalibration (chosen by 5-fold CV Brier on val: {chosen})")
        print(cal_df[cols].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
        chosen_row = cal_df[cal_df.method == chosen].iloc[0]
        params = fitted[chosen].params()
        #isotonic: store the fitted step function so predict.py can rebuild it
        if chosen == 'isotonic':
            iso = fitted[chosen].iso
            params.update(x=iso.X_thresholds_.tolist(), y=iso.y_thresholds_.tolist())
        calibration = dict(method=chosen, params=params,
                           threshold=float(chosen_row['val_threshold']))

    #Saved model for interpretability (GNNExplainer) and the Streamlit demo
    if args.save_model:
        model_dir = RESULTS_DIR / 'models'
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_dir / f'graphsage_{run}.pt')
        with open(model_dir / f'graphsage_{run}.json', 'w') as f:
            json.dump(dict(args=vars(args), hidden_dims=r['hidden_dims'], in_dim=int(data.num_features),
                           uncalibrated_threshold=thr, calibration=calibration), f, indent=2)
        print(f"Saved model to {model_dir / f'graphsage_{run}.pt'}")

    # Learning curve: train vs val loss with best epoch marked
    plt.figure(figsize=(7, 4))
    plt.plot(hist.epoch, hist.train_loss, label = 'train loss')
    plt.plot(hist.epoch, hist.val_loss, label = 'val loss')
    plt.axvline(best_epoch, ls='--', c='grey', label=f'Best Epoch ({best_epoch})')
    plt.xlabel('Epoch')
    plt.ylabel('Weighted Cross-Entropy Loss' if not args.no_class_weights else 'Cross-Entropy Loss')
    plt.title(f'GraphSAGE learning curve ({run})')
    plt.legend()
    plt.savefig(FIGURES_DIR / f'12_GraphSAGE_Learning_Curve_{run}.png', dpi=150, bbox_inches='tight')

    #test F1 per timestep, shows collapse after step 43
    steps = sorted(set(ts))
    f1s = [f1_score(test_y[ts == s], pred[ts == s], zero_division=0) for s in steps]
    plt.figure(figsize=(7, 4))
    plt.bar(steps, f1s)
    plt.xlabel("Time Step")
    plt.ylabel("Illicit F1")
    plt.title(f'GraphSAGE Test F1 per Time Step ({run})')
    plt.savefig(FIGURES_DIR / f'13_GraphSAGE_F1_Per_Step_{run}.png', dpi=150, bbox_inches='tight')
    plt.close('all')

    return model, data

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--features', choices=FEATURE_SET_NAMES, default='all')
    p.add_argument('--seed', type=int, default=SEED)

    #model and optimiser
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--norm', choices=['batch', 'layer', 'none'], default='batch')
    p.add_argument('--aggr', choices=['mean', 'max'], default='mean')
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--wd', type=float, default=5e-4) #L2 weight decay
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--patience', type=int, default=30) #set >= epochs to disable early stopping

    #experiments
    p.add_argument('--scaler', choices=['quantile', 'standard'], default='quantile')
    p.add_argument('--clip', type=float, default=None)
    p.add_argument('--no-class-weights', action='store_true')
    p.add_argument('--no-edges', action='store_true')
    p.add_argument('--tag', default='')

    #evaluation and outputs
    p.add_argument('--val-only', action='store_true') #train + validate, skip test entirely
    p.add_argument('--no-calibration', action='store_true')
    p.add_argument('--save-model', action='store_true') #writes results/models/graphsage_{run}.pt + .json
    return p.parse_args(argv)

if __name__ == '__main__':
    main(parse_args())
