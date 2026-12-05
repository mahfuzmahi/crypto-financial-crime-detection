import pandas as pd
import networkx as nx
import streamlit as st

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from src.config import RAW_DATA_DIR, SEED
from src.graph_data import TRAIN_END, VAL_END, FEATURE_SETS

FEATURES = FEATURE_SETS['all']
THRESHOLDS = {'RandomForest': 0.5, 'HistGradientBoosting': 0.5}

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

def load_test():
    # get the labelled test transactions
    data = load_data()
    return data[(data['label'] >= 0) & (data['time_step'] > VAL_END)]

@st.cache_resource(show_spinner=False)
def train_models():
    # get the labelled training transactions
    data = load_data()
    train = data[(data['label'] >= 0) & (data['time_step'] <= TRAIN_END)]

    # train the models
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=SEED, n_jobs=-1)
    gb = HistGradientBoostingClassifier(class_weight='balanced', random_state=SEED)
    rf.fit(train[FEATURES], train['label'])
    gb.fit(train[FEATURES], train['label'])
    return {'RandomForest': rf, 'HistGradientBoosting': gb}

@st.cache_data(show_spinner=False)
def predict_all():
    # predict every transaction with each model
    data = load_data()
    results = []
    for model_name, model in train_models().items():
        probabilities = model.predict_proba(data[FEATURES])[:, 1]
        results.append(pd.DataFrame({'model': model_name, 'txId': data['txId'], 'time_step': data['time_step'], 'label': data['label'], 'prob': probabilities}))
    return pd.concat(results, ignore_index=True)

@st.cache_data(show_spinner=False)
def top_features(model_name, n=5):
    # shuffle each feature and measure the drop in pr-auc
    test = load_test()
    model = train_models()[model_name]
    importance = permutation_importance(model, test[FEATURES], test['label'], scoring='average_precision', n_repeats=3, random_state=SEED, n_jobs=-1)
    
    # check correlations with the class label
    data = load_data()
    labelled = data[data['label'] >= 0]
    corr = labelled[FEATURES].corrwith(labelled['label'])

    results = pd.DataFrame({
        'feature': FEATURES,
        'type': ['local' if i <= 93 else 'aggregated' for i in range(1, 166)],
        'importance': importance.importances_mean,
        'corr': corr.to_numpy()
    })
    return results.sort_values('importance', ascending=False).head(n).round(4)

@st.cache_resource(show_spinner=False)
def load_graph():
    # build the transaction graph
    edges = pd.read_csv(RAW_DATA_DIR / 'elliptic_txs_edgelist.csv')
    return nx.from_pandas_edgelist(edges, 'txId1', 'txId2')