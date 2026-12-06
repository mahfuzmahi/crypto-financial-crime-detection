#Builds Elliptic Transaction graph as a PyTorch Geometric Data object for GraphSAGE
#Nodes = Transactions, Edges = Bitcoin flows
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, SEED
#Temporal split: train steps 1-29, validate 30-34, test 35-49
TRAIN_END, VAL_END = 29, 34

FEATURE_SETS = {
    #93 local features (transaction's own info)
    'local': [f'feat_{i}' for i in range(1, 94)],
    #93 local + 72 aggregated features (summaries of node neighbors)
    'all': [f'feat_{i}' for i in range(1, 166)]
}

SELECTION_DIR = PROCESSED_DATA_DIR / 'aligned' / 'selection'
for _m in ['filter', 'wrapper', 'embedded']:
    if (SELECTION_DIR / f'{_m}_features.csv').exists():
        FEATURE_SETS[_m] = pd.read_csv(SELECTION_DIR / f'{_m}_features.csv')['feature'].tolist()
FEATURE_SET_NAMES = list(FEATURE_SETS) + ['pca']

def correlated_features():
    pairs = pd.read_csv(PROCESSED_DATA_DIR / 'aligned' / 'extraction' / 'correlated_pairs.csv')
    corr = set(pairs.feature_1) | set(pairs.feature_2)
    return [c for c in FEATURE_SETS['all'] if c in corr]

def feature_pipeline(feature_set, scaler_name='quantile'):
    scaler = (QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=SEED)
              if scaler_name == 'quantile' else StandardScaler())
    if feature_set == 'pca':
        corr = correlated_features()
        keep = [c for c in FEATURE_SETS['all'] if c not in corr]
        reduce = ColumnTransformer([('pca', PCA(n_components=0.95, svd_solver='full'), corr),
                                    ('keep', 'passthrough', keep)], verbose_feature_names_out=False)
    else:
        reduce = ColumnTransformer([('keep', 'passthrough', FEATURE_SETS[feature_set])],
                                   verbose_feature_names_out=False)
    return Pipeline([('scale', scaler), ('reduce', reduce)]).set_output(transform='pandas')

#Col 0 = txId, col1 = time step, cols 2-166 = anonymised features
def build_graph(feature_set='all', scaler_name='quantile'):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    feats = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_features.csv', header=None)
    feats.columns = ['txId', 'time_step'] + [f'feat_{i}' for i in range(1, 166)]
    classes = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_classes.csv')
    edges = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_edgelist.csv')

    #left merge keeps all transactions, including unlabeled
    df = feats.merge(classes, on='txId', how='left')
    #1 = illicit, 0 = licit, -1 = unknown (kept in graph for message passing, excluded from loss)
    df['label'] = df['class'].map({'1': 1, '2':0}).fillna(-1).astype(int)

    #txId -> node index
    id2idx = pd.Series(np.arange(len(df)), index=df['txId'])
    src = id2idx.loc[edges['txId1']].to_numpy()
    dst = id2idx.loc[edges['txId2']].to_numpy()
    #undirected so info flows both ways along transactions
    edge_index = to_undirected(torch.tensor(np.vstack([src, dst]), dtype=torch.long))

    #masks select labelled nodes per time window, no test leakage
    ts = df['time_step'].to_numpy()
    labeled = df['label'].to_numpy() >= 0
    train_mask = labeled & (ts <= TRAIN_END)
    val_mask = labeled & (ts > TRAIN_END) & (ts <= VAL_END)
    test_mask = labeled & (ts > VAL_END)

    pipe = feature_pipeline(feature_set, scaler_name)
    pipe.fit(df.loc[ts <= TRAIN_END, FEATURE_SETS['all']])
    X = pipe.transform(df[FEATURE_SETS['all']])
    x = X.to_numpy(dtype=np.float32)
    if feature_set == 'pca':
        pca = pipe.named_steps['reduce'].named_transformers_['pca']
        print(f"PCA: {pca.n_components_} components, {pca.explained_variance_ratio_.sum():.2%} variance")    
    data = Data(
        x=torch.from_numpy(x),
        edge_index=edge_index,
        y=torch.tensor(df['label'].to_numpy(), dtype=torch.long),
        #per timestep evaluation
        time_step=torch.tensor(ts, dtype=torch.long),
        train_mask=torch.from_numpy(train_mask),
        val_mask=torch.from_numpy(val_mask),
        test_mask=torch.from_numpy(test_mask),
        feature_names=list(X.columns),
        tx_id=torch.tensor(df['txId'].to_numpy(), dtype=torch.long),
    )

    #one file per feature set
    suffix = '' if scaler_name == 'quantile' else f'_{scaler_name}'
    out = PROCESSED_DATA_DIR / f'elliptic_graph_{feature_set}{suffix}.pt'
    torch.save(data, out)
    joblib.dump(pipe, PROCESSED_DATA_DIR / f'feature_pipeline_{feature_set}{suffix}.joblib')
    print(data)
    print(f"train/val/test labeled nodes: {train_mask.sum():,} / {val_mask.sum():,} / {test_mask.sum():,}")
    print(f"illicit rate train/val/test: "
          f"{df.loc[train_mask, 'label'].mean():.2%} / {df.loc[val_mask, 'label'].mean():.2%} / {df.loc[test_mask, 'label'].mean():.2%}")
    print(f"saved in {out}")
    return data

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', choices=FEATURE_SET_NAMES, default='all')
    p.add_argument('--scaler', choices=['quantile', 'standard'], default='quantile')
    args = p.parse_args()
    build_graph(args.features, args.scaler)
