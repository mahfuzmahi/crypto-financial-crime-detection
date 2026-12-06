#Probability calibration for GraphSAGE outputs
#All calibrators are fitted on the validation period (steps 30-34) only, never on test
#Input is the logit margin m = z_illicit - z_licit, so softmax prob = sigmoid(m)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score)

EPS = 1e-7


class Uncalibrated:
    #Raw softmax probability, the reference point
    def fit(self, m, y):
        return self

    def predict(self, m):
        return expit(m)

    def params(self):
        return {}


def logistic_nll(z, y):
    #Mean binary cross-entropy of sigmoid(z), written with logaddexp so large logits cannot overflow
    return float(np.mean(np.logaddexp(0, z) - y * z))


class Temperature:
    #One parameter T: p = sigmoid(m / T). Keeps ranking (PR-AUC unchanged), fixes over/under-confidence
    def fit(self, m, y):
        res = minimize_scalar(lambda log_t: logistic_nll(m / np.exp(log_t), y), bounds=(-4, 4), method='bounded')
        self.T = float(np.exp(res.x))
        return self

    def predict(self, m):
        return expit(m / self.T)

    def params(self):
        return {'T': self.T}


class Platt:
    #Two parameters: p = sigmoid(a*m + b). The bias b can undo the shift caused by class-weighted loss
    def fit(self, m, y):
        #Unregularised logistic fit on the margin, element-wise ops only (no BLAS matmul overflow)
        def grad(ab):
            r = expit(ab[0] * m + ab[1]) - y
            return np.array([np.mean(r * m), np.mean(r)])
        res = minimize(lambda ab: logistic_nll(ab[0] * m + ab[1], y), x0=[1.0, 0.0], jac=grad, method='L-BFGS-B')
        self.a, self.b = float(res.x[0]), float(res.x[1])
        return self

    def predict(self, m):
        return expit(self.a * m + self.b)

    def params(self):
        return {'a': self.a, 'b': self.b}


class Isotonic:
    #Non-parametric monotone step function, flexible but can overfit small validation sets
    def fit(self, m, y):
        self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(m, y)
        return self

    def predict(self, m):
        return self.iso.predict(m)

    def params(self):
        return {'n_steps': int(len(self.iso.X_thresholds_))}


METHODS = {'uncalibrated': Uncalibrated, 'temperature': Temperature,
           'platt': Platt, 'isotonic': Isotonic}


def ece(y, p, n_bins=10):
    #Expected Calibration Error with equal-width bins: weighted gap between predicted and observed illicit rate
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            total += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(total)


def pick_threshold(y, p):
    #F1-optimal threshold, same rule as graph_sage.pick_threshold
    P, R, T = precision_recall_curve(y, p)
    f1 = 2 * P[:-1] * R[:-1] / (P[:-1] + R[:-1] + 1e-12)
    return float(T[f1.argmax()])


def threshold_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return dict(precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                flagged=int(pred.sum()))


def cv_brier(method, m, y, seed, k=5):
    #Out-of-fold Brier score inside the validation period, used to choose a method without touching test
    oof = np.zeros(len(y), dtype=float)
    for tr, ev in StratifiedKFold(k, shuffle=True, random_state=seed).split(m, y):
        oof[ev] = METHODS[method]().fit(m[tr], y[tr]).predict(m[ev])
    return float(brier_score_loss(y, oof))


def calibrate_and_evaluate(val_m, val_y, test_m, test_y, seed, tol=0.02):
    #Fit every method on validation, choose by 5-fold CV Brier on validation, then report all on test once
    val_m, test_m = np.asarray(val_m, float), np.asarray(test_m, float)
    val_y, test_y = np.asarray(val_y, int), np.asarray(test_y, int)
    cv = {name: cv_brier(name, val_m, val_y, seed) for name in METHODS}
    #METHODS is ordered simplest -> most flexible; take the simplest within 2% of the best CV Brier
    best = min(cv.values())
    chosen = next(name for name in METHODS if cv[name] <= best * (1 + tol))

    rows, fitted, test_probs = [], {}, {}
    for name, cls in METHODS.items():
        cal = cls().fit(val_m, val_y)
        fitted[name] = cal
        pv, pt = cal.predict(val_m), cal.predict(test_m)
        test_probs[name] = pt
        thr = pick_threshold(val_y, pv)
        row = dict(method=name, chosen=name == chosen, val_cv_brier=cv[name],
                   test_brier=brier_score_loss(test_y, pt), test_ece=ece(test_y, pt),
                   test_log_loss=log_loss(test_y, np.clip(pt, EPS, 1 - EPS), labels=[0, 1]),
                   test_pr_auc=average_precision_score(test_y, pt),
                   test_mean_prob=float(pt.mean()), test_illicit_rate=float(test_y.mean()),
                   val_threshold=thr)
        row.update({f'{k}_at_val_thr': v for k, v in threshold_metrics(test_y, pt, thr).items()})
        row.update({f'{k}_at_0.5': v for k, v in threshold_metrics(test_y, pt, 0.5).items()})
        row.update({f'param_{k}': v for k, v in cal.params().items()})
        rows.append(row)
    return pd.DataFrame(rows), chosen, fitted, test_probs


def reliability_plot(y, probs, path, title):
    #Reliability diagram: quantile bins so each point has the same number of transactions
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6, 7), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], ls='--', c='grey', label='Perfect calibration')
    for name, p in probs.items():
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy='quantile')
        ax.plot(mean_pred, frac_pos, marker='o', label=name)
        ax2.hist(p, bins=20, range=(0, 1), histtype='step', label=name)
    ax.set_ylabel('Observed illicit fraction')
    ax.set_title(title)
    ax.legend()
    ax2.set_yscale('log')
    ax2.set_xlabel('Predicted illicit probability')
    ax2.set_ylabel('Count')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)