#Load final saved GraphSAGE model & score every transaction with calibrated probabilities
#used by Streamlit demo & interpretability work
#  python -m src.predict                                   (final model: all features, tuned, seed 3)
#  python -m src.predict --model graphsage_local_s1_tuned  (any model saved with --save-model)
#In Python:
#  from src.predict import load_model, load_graph, predict
#  model, cfg = load_model(); data = load_graph(cfg); df, thr = predict(model, cfg, data)
import argparse
import json
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import precision_score, recall_score, f1_score

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR
from src.graph_data import TRAIN_END, VAL_END
from src.graph_sage import GraphSAGE

#Chosen by highest validation PR-AUC among the 3 tuned all-feature seeds (0.9805)
FINAL_MODEL = 'graphsage_all_s3_tuned'
MODEL_DIR = RESULTS_DIR / 'models'


def load_model(name=FINAL_MODEL):
    #Rebuilds the architecture from the saved .json, then loads the trained weights
    with open(MODEL_DIR / f'{name}.json') as f:
        cfg = json.load(f)
    a = cfg['args']
    model = GraphSAGE(cfg['in_dim'], cfg['hidden_dims'], a['dropout'], norm=a['norm'], aggr=a.get('aggr', 'mean'))
    model.load_state_dict(torch.load(MODEL_DIR / f'{name}.pt', map_location='cpu'))
    model.eval()
    return model, cfg


def load_graph(cfg):
    #Same graph file and preprocessing flags the model was trained with
    a = cfg['args']
    suffix = '' if a['scaler'] == 'quantile' else f"_{a['scaler']}"
    data = torch.load(PROCESSED_DATA_DIR / f"elliptic_graph_{a['features']}{suffix}.pt",
                      weights_only=False, map_location='cpu')
    if a.get('clip') is not None:
        data.x = data.x.clamp(-a['clip'], a['clip'])
    if a.get('no_edges'):
        data.edge_index = torch.empty(2, 0, dtype=torch.long)
    return data


def calibrate(margin, cfg):
    #Turns the logit margin into a calibrated illicit probability using the saved calibrator
    cal = cfg.get('calibration')
    if not cal:
        return expit(margin), cfg['uncalibrated_threshold']
    p = cal['params']
    if cal['method'] == 'platt':
        prob = expit(p['a'] * margin + p['b'])
    elif cal['method'] == 'temperature':
        prob = expit(margin / p['T'])
    elif cal['method'] == 'uncalibrated':
        prob = expit(margin)
    else:
        raise ValueError(f"'{cal['method']}' calibration can't be rebuilt from saved parameters, "
                         f"use a model whose calibration is platt or temperature")
    return prob, cal['threshold']


@torch.no_grad()
def predict(model, cfg, data):
    #One row per transaction (node order = row order of elliptic_txs_features.csv)
    out = model(data.x, data.edge_index)
    margin = (out[:, 1] - out[:, 0]).numpy()
    prob, thr = calibrate(margin, cfg)
    ts = data.time_step.numpy()
    period = np.where(ts <= TRAIN_END, 'train', np.where(ts <= VAL_END, 'val', 'test'))
    df = pd.DataFrame(dict(time_step=ts, period=period,
                           label=data.y.numpy(),  #1 illicit, 0 licit, -1 unknown
                           prob_illicit=prob, flagged=prob >= thr))
    return df, thr


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=FINAL_MODEL)
    p.add_argument('--out', default=None) #default results/predictions_{model}.csv
    p.add_argument('--no-txid', action='store_true') #skip reading txIds from the raw features CSV
    args = p.parse_args()

    model, cfg = load_model(args.model)
    data = load_graph(cfg)
    df, thr = predict(model, cfg, data)
    if not args.no_txid:
        tx = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_features.csv', header=None, usecols=[0])[0]
        df.insert(0, 'txId', tx.to_numpy())

    out = args.out or RESULTS_DIR / f'predictions_{args.model.removeprefix("graphsage_")}.csv'
    df.to_csv(out, index=False)

    cal = cfg.get('calibration') or {}
    print(f"Model {args.model} | calibration {cal.get('method', 'none')} | threshold {thr:.3f}")
    print(df.groupby('period', sort=False)['flagged'].agg(transactions='size', flagged='sum').to_string())
    #Sanity check: should match the test F1 printed when the model was trained
    t = df[(df.period == 'test') & (df.label >= 0)]
    print(f"Test (labelled): precision {precision_score(t.label, t.flagged):.4f} | "
          f"recall {recall_score(t.label, t.flagged):.4f} | f1 {f1_score(t.label, t.flagged):.4f}")
    print(f"Saved {len(df):,} predictions to {out}")


if __name__ == '__main__':
    main()
