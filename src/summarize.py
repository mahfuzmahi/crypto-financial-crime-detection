#Mean +/- std across seeds for GraphSAGE runs that share a --tag (report section 7.1)
#Example: python -m src.summarize --features all --tag tuned
import argparse
import pandas as pd

from src.config import RESULTS_DIR
from src.graph_data import FEATURE_SET_NAMES

METRICS = ['precision', 'recall', 'f1', 'pr_auc', 'threshold', 'fp', 'fn', 'best_val_pr_auc',
           'f1_35_42', 'f1_43_49', 'pr_auc_35_42', 'pr_auc_43_49', 'train_time_s', 'best_epoch']
CAL_METRICS = ['test_brier', 'test_ece', 'test_pr_auc', 'val_threshold', 'f1_at_val_thr',
               'precision_at_0.5', 'recall_at_0.5', 'f1_at_0.5']


def mean_std(df, cols, by=None):
    cols = [c for c in cols if c in df.columns]
    g = df.groupby(by)[cols] if by else df[cols]
    out = g.agg(['mean', 'std']).round(4)
    #'0.7012 +/- 0.0150' strings for pasting into the report
    pretty = pd.DataFrame({c: out[c]['mean'].astype(str) + ' +/- ' + out[c]['std'].astype(str) for c in cols}
                          if by else {c: [f"{out.loc['mean', c]} +/- {out.loc['std', c]}"] for c in cols})
    return pretty


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features', choices=FEATURE_SET_NAMES, default='all')
    p.add_argument('--tag', required=True)
    args = p.parse_args()

    files = sorted(RESULTS_DIR.glob(f'graphsage_metrics_{args.features}_s*_{args.tag}.csv'))
    if not files:
        raise SystemExit(f"No files match results/graphsage_metrics_{args.features}_s*_{args.tag}.csv")
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"{len(runs)} runs (seeds {sorted(runs['seed'].tolist())})")
    summary = mean_std(runs, METRICS).T.rename(columns={0: 'mean +/- std'})
    print(summary.to_string())
    summary.to_csv(RESULTS_DIR / f'summary_graphsage_{args.features}_{args.tag}.csv')

    cal_files = sorted(RESULTS_DIR.glob(f'graphsage_calibration_{args.features}_s*_{args.tag}.csv'))
    if cal_files:
        cal = pd.concat([pd.read_csv(f) for f in cal_files], ignore_index=True)
        cal_summary = mean_std(cal, CAL_METRICS, by='method').T
        print("\nCalibration across seeds:")
        print(cal_summary.to_string())
        print("\nMethod chosen per seed:", cal[cal.chosen].set_index('run')['method'].to_dict())
        cal_summary.to_csv(RESULTS_DIR / f'summary_calibration_{args.features}_{args.tag}.csv')


if __name__ == '__main__':
    main()
