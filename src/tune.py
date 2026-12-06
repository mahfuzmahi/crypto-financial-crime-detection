#Hyperparameter tuning for GraphSAGE with Optuna (TPE sampler + median pruning)
#Objective: best validation PR-AUC (steps 30-34). The test set (35-49) is never evaluated here
#The study is stored in SQLite, so an interrupted run resumes where it stopped
import argparse
import json
import optuna
import pandas as pd
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR, FIGURES_DIR, SEED
from src.graph_sage import train, parse_args as sage_args
from src.graph_data import FEATURE_SET_NAMES

#Search space from the Intermediate Progress Report II
SEARCH_SPACE = {
    'layers': [1, 2, 3],
    'hidden': [32, 64, 128, 256],
    'dropout': (0.2, 0.8),
    'lr': (1e-3, 1e-2),      #log scale
    'wd': (1e-5, 1e-2),      #log scale
    'aggr': ['mean', 'max'],
    'norm': ['batch', 'layer', 'none'],
}


def suggest(trial):
    s = SEARCH_SPACE
    return dict(
        layers=trial.suggest_categorical('layers', s['layers']),
        hidden=trial.suggest_categorical('hidden', s['hidden']),
        dropout=trial.suggest_float('dropout', *s['dropout']),
        lr=trial.suggest_float('lr', *s['lr'], log=True),
        wd=trial.suggest_float('wd', *s['wd'], log=True),
        aggr=trial.suggest_categorical('aggr', s['aggr']),
        norm=trial.suggest_categorical('norm', s['norm']),
    )


def make_objective(features, seed, epochs, patience):
    def objective(trial):
        params = suggest(trial)
        argv = ['--features', features, '--seed', str(seed), '--epochs', str(epochs),
                '--patience', str(patience), '--val-only']
        for k, v in params.items():
            argv += [f'--{k}', str(v)]
        args = sage_args(argv)

        def on_epoch(epoch, best_auc):
            trial.report(best_auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        r = train(args, on_epoch=on_epoch, verbose=False)
        trial.set_user_attr('best_epoch', r['best_epoch'])
        trial.set_user_attr('stopped_epoch', r['stopped_epoch'])
        trial.set_user_attr('train_time_s', round(r['train_time'], 1))
        return r['best_val_pr_auc']
    return objective


def log_trial(study, trial):
    val = f"{trial.value:.4f}" if trial.value is not None else '-'
    try:
        best = f"{study.best_value:.4f}"
    except ValueError:  #no completed trial yet
        best = '-'
    print(f"trial {trial.number:3d} {trial.state.name:8s} val PR-AUC {val} | best {best} | {trial.params}")


def save_outputs(study, features, seed):
    df = study.trials_dataframe(attrs=('number', 'value', 'state', 'params', 'user_attrs', 'duration'))
    df.columns = [c.replace('params_', '').replace('user_attrs_', '') for c in df.columns]
    df = df.rename(columns={'value': 'val_pr_auc'})
    df['duration_s'] = df['duration'].dt.total_seconds().round(1)
    df = df.drop(columns='duration').sort_values('val_pr_auc', ascending=False)
    df.to_csv(RESULTS_DIR / f'tuning_trials_graphsage_{features}.csv', index=False)

    done = df[df.state == 'COMPLETE']
    pruned = df[df.state == 'PRUNED']
    best = study.best_trial
    summary = dict(features=features, tuning_seed=seed, objective='val PR-AUC (steps 30-34)',
                   best_val_pr_auc=best.value, best_params=best.params,
                   best_epoch=best.user_attrs.get('best_epoch'),
                   n_trials=len(df), n_complete=len(done), n_pruned=len(pruned),
                   total_wall_clock_s=float(df['duration_s'].sum()),
                   search_space={k: list(v) for k, v in SEARCH_SPACE.items()})
    with open(RESULTS_DIR / f'tuning_best_graphsage_{features}.json', 'w') as f:
        json.dump(summary, f, indent=2)

    #BatchNorm vs LayerNorm vs none, and mean vs max, across completed trials
    for col in ['norm', 'aggr', 'layers']:
        g = done.groupby(col)['val_pr_auc'].agg(['count', 'max', 'median', 'mean']).round(4)
        g.to_csv(RESULTS_DIR / f'tuning_by_{col}_graphsage_{features}.csv')
        print(f"\nVal PR-AUC by {col} (completed trials):\n{g}")

    #Tuning history plot: every trial plus best-so-far
    order = df.sort_values('number')
    plt.figure(figsize=(7, 4))
    for state, marker in [('COMPLETE', 'o'), ('PRUNED', 'x')]:
        sub = order[order.state == state]
        plt.scatter(sub.number, sub.val_pr_auc, marker=marker, alpha=0.7, label=state.lower())
    plt.plot(order.number, order.val_pr_auc.cummax(), c='k', label='best so far')
    plt.xlabel('Trial')
    plt.ylabel('Validation PR-AUC')
    plt.title(f'GraphSAGE tuning history ({features})')
    plt.legend()
    plt.savefig(FIGURES_DIR / f'15_GraphSAGE_Tuning_History_{features}.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nBest val PR-AUC {best.value:.4f} (trial {best.number}) | "
          f"{len(done)} complete, {len(pruned)} pruned | {summary['total_wall_clock_s'] / 60:.1f} min total")
    flags = ' '.join(f'--{k} {v}' for k, v in best.params.items())
    print("\nFinal runs (3 seeds, test evaluated once per seed):")
    for s in (1, 2, 3):
        print(f"python -m src.graph_sage --features {features} --seed {s} {flags} --tag tuned --save-model")
    print(f"python -m src.summarize --features {features} --tag tuned")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features', choices=FEATURE_SET_NAMES, default='all')
    p.add_argument('--trials', type=int, default=50) #total trials for this study, counting earlier runs
    p.add_argument('--seed', type=int, default=SEED) #one fixed seed for all trials
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--patience', type=int, default=30)
    p.add_argument('--timeout', type=float, default=None) #seconds, stop starting new trials after this
    p.add_argument('--no-prune', action='store_true')
    p.add_argument('--summary-only', action='store_true') #rewrite CSV/plot from the saved study
    args = p.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    pruner = (optuna.pruners.NopPruner() if args.no_prune
              else optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=40))
    study = optuna.create_study(
        study_name=f'graphsage_{args.features}', direction='maximize', load_if_exists=True,
        storage=f"sqlite:///{RESULTS_DIR / f'optuna_graphsage_{args.features}.db'}",
        sampler=optuna.samplers.TPESampler(seed=args.seed), pruner=pruner)

    finished = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE,
                                                       optuna.trial.TrialState.PRUNED)]
    remaining = max(args.trials - len(finished), 0)
    if not args.summary_only and remaining:
        print(f"Tuning GraphSAGE ({args.features}): {remaining} trials to run "
              f"({len(finished)} already in the study)")
        study.optimize(make_objective(args.features, args.seed, args.epochs, args.patience),
                       n_trials=remaining, timeout=args.timeout, callbacks=[log_trial])
    save_outputs(study, args.features, args.seed)


if __name__ == '__main__':
    main()
