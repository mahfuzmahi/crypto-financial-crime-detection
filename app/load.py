import json
import numpy as np
import pandas as pd
import networkx as nx
import streamlit as st
import torch

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from src.config import RAW_DATA_DIR, SEED
from src.graph_data import TRAIN_END, VAL_END, FEATURE_SETS
from src.graph_sage import pick_threshold

# from src.predict import FINAL_MODEL, MODEL_DIR, load_model, predict, load_graph as load_model_graph

FEATURES = FEATURE_SETS['all']

@st.cache_data(show_spinner=False)
def load_data():
    # load the original files
    features = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_features.csv', header=None)
    features.columns = ['txId', 'time_step'] + FEATURES
    classes = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_classes.csv')

    # add the class labels
    data = features.merge(classes, on='txId', how='left')
    data['label'] = data['class'].map({'1': 1, '2': 0}).fillna(-1).astype(int)
    return data.drop(columns='class')

def load_val():
    # get the labeled validation transactions
    data = load_data()
    return data[(data['label'] >= 0) & (data['time_step'] > TRAIN_END) & (data['time_step'] <= VAL_END)]

@st.cache_resource(show_spinner=False)
def train_models():
    # get the labeled training transactions
    data = load_data()
    train = data[(data['label'] >= 0) & (data['time_step'] <= TRAIN_END)]

    # train the models
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=SEED, n_jobs=-1)
    gb = HistGradientBoostingClassifier(class_weight='balanced', random_state=SEED)
    rf.fit(train[FEATURES], train['label'])
    gb.fit(train[FEATURES], train['label'])
    return {'RandomForest': rf, 'HistGradientBoosting': gb}

@st.cache_data(show_spinner=False)
def pick_thresholds():
    # pick the threshold with the best f1 on validation
    val = load_val()
    thresholds = {}
    for model_name, model in train_models().items():
        probabilities = model.predict_proba(val[FEATURES])[:, 1]
        thresholds[model_name] = pick_threshold(val['label'], probabilities)

    # # graphsage threshold was already picked on validation
    # with open(MODEL_DIR / f'{FINAL_MODEL}.json') as f:
    #     thresholds['GraphSAGE'] = json.load(f)['calibration']['threshold']
    return thresholds

# @st.cache_resource(show_spinner=False)
# def load_graphsage():
#     # load the tuned graphsage model and the graph it was trained on
#     model, config = load_model()
#     graph = load_model_graph(config)
#     return model, config, graph

@st.cache_data(show_spinner=False)
def predict_all():
    # predict every transaction with each model
    data = load_data()
    results = []
    for model_name, model in train_models().items():
        probabilities = model.predict_proba(data[FEATURES])[:, 1]
        results.append(pd.DataFrame({'model': model_name, 'txId': data['txId'], 'time_step': data['time_step'], 'label': data['label'], 'prob': probabilities}))

    # # graphsage nodes are in the same order as the features file
    # model, config, graph = load_graphsage()
    # scores, _ = predict(model, config, graph)
    # results.append(pd.DataFrame({'model': 'GraphSAGE', 'txId': data['txId'], 'time_step': data['time_step'], 'label': data['label'], 'prob': scores['prob_illicit'].to_numpy()}))
    return pd.concat(results, ignore_index=True)

# def graphsage_importance(n_repeats=3):
#     # shuffle each feature across the whole graph and measure the drop in val pr-auc
#     model, _, graph = load_graphsage()
#     val = graph.val_mask
#     labels = graph.y[val].numpy()
#     generator = torch.Generator().manual_seed(SEED)

#     with torch.no_grad():
#         out = model(graph.x, graph.edge_index)
#         base = average_precision_score(labels, (out[val, 1] - out[val, 0]).numpy())
#         drops = []
#         for i in range(graph.x.shape[1]):
#             scores = []
#             for _ in range(n_repeats):
#                 x = graph.x.clone()
#                 x[:, i] = x[torch.randperm(len(x), generator=generator), i]
#                 out = model(x, graph.edge_index)
#                 scores.append(base - average_precision_score(labels, (out[val, 1] - out[val, 0]).numpy()))
#             drops.append(np.mean(scores))
#     return np.array(drops)

@st.cache_data(show_spinner=False)
def top_features(model_name, n=5):
    # shuffle each feature and measure the drop in pr-auc
    # if model_name == 'GraphSAGE':
    #     importance = graphsage_importance()
    # else:
    val = load_val()
    model = train_models()[model_name]
    importance = permutation_importance(model, val[FEATURES], val['label'], scoring='average_precision', n_repeats=3, random_state=SEED, n_jobs=-1).importances_mean

    # check correlations with the class label on the training set
    data = load_data()
    train = data[(data['label'] >= 0) & (data['time_step'] <= TRAIN_END)]
    corr = train[FEATURES].corrwith(train['label'])
    results = pd.DataFrame({
        'feature': FEATURES,
        'type': ['local' if i <= 93 else 'aggregated' for i in range(1, 166)],
        'importance': importance,
        'corr': corr.to_numpy()
    })
    return results.sort_values('importance', ascending=False).head(n).round(4)

@st.cache_resource(show_spinner=False)
def load_graph():
    # build the transaction graph
    edges = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_edgelist.csv')
    return nx.from_pandas_edgelist(edges, 'txId1', 'txId2')

THRESHOLDS = pick_thresholds()