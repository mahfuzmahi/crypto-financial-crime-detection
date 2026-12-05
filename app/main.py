import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, confusion_matrix, precision_recall_curve

from src.config import SEED
from src.graph_data import TRAIN_END, VAL_END
from app.load import THRESHOLDS, load_data, predict_all, top_features, load_graph

def get_scores(labels, probabilities, threshold):
    # eval the illicit class
    predictions = (probabilities >= threshold).astype(int)
    return {
        'threshold': threshold,
        'precision': precision_score(labels, predictions, zero_division=0),
        'recall': recall_score(labels, predictions, zero_division=0),
        'f1': f1_score(labels, predictions, zero_division=0),
        'pr_auc': average_precision_score(labels, probabilities)
    }

def show_data(data):
    # count the labeled transactions per time step
    labeled = data[data['label'] >= 0]
    counts = pd.crosstab(labeled['time_step'], labeled['label'])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(counts.index, counts[0], label='licit')
    ax.bar(counts.index, counts[1], bottom=counts[0], label='illicit', color='tab:red')
    ax.axvline(TRAIN_END + 0.5, color='gray', linestyle='--', linewidth=1)
    ax.axvline(VAL_END + 0.5, color='gray', linestyle='--', linewidth=1)
    ax.set_xlabel('time step')
    ax.set_ylabel('transactions')
    ax.legend()
    st.pyplot(fig)

    # count the transactions in each class
    classes = data['label'].map({1: 'illicit', 0: 'licit', -1: 'unknown'})
    st.dataframe(classes.value_counts(), width=250)

def show_results(test):
    # evaluate each model on the test set
    results = []
    for model_name, group in test.groupby('model', sort=False):
        threshold = THRESHOLDS[model_name]
        scores = get_scores(group['label'], group['prob'], threshold)

        # split the test set at the market shutdown
        before = group[group['time_step'] <= 42]
        after = group[group['time_step'] >= 43]
        scores['f1_35_42'] = get_scores(before['label'], before['prob'], threshold)['f1']
        scores['f1_43_49'] = get_scores(after['label'], after['prob'], threshold)['f1']
        results.append({'model': model_name, **scores})
    st.dataframe(pd.DataFrame(results).round(4), hide_index=True)

    # f1 for each test time step
    st.subheader('F1 per time step')
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for model_name, group in test.groupby('model', sort=False):
        steps = sorted(group['time_step'].unique())
        f1s = []
        for step in steps:
            rows = group[group['time_step'] == step]
            f1s.append(f1_score(rows['label'], rows['prob'] >= THRESHOLDS[model_name], zero_division=0))
        ax.plot(steps, f1s, marker='o', markersize=3, label=model_name)
    ax.set_xlabel('time step')
    ax.set_ylabel('f1')
    ax.legend()
    st.pyplot(fig)

def show_threshold(test):
    # pick a model and thres
    model_name = st.selectbox('Model', list(THRESHOLDS), key='threshold_model')
    group = test[test['model'] == model_name]
    threshold = st.slider('Threshold', 0.01, 0.99, THRESHOLDS[model_name], 0.01, key=f'threshold_{model_name}')

    # conf matrix and scores at this threshold
    predictions = (group['prob'] >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(group['label'], predictions).ravel()
    scores = get_scores(group['label'], group['prob'], threshold)
    scores['accuracy'] = (tp + tn) / len(group)
    left, right = st.columns(2)
    left.dataframe(pd.DataFrame([[tn, fp], [fn, tp]], index=['licit', 'illicit'], columns=['pred licit', 'pred illicit']))
    right.dataframe(pd.Series(scores, name='score').drop(['threshold', 'pr_auc']).round(4))

    # precision recall curve with the current thres marked
    precision, recall, _ = precision_recall_curve(group['label'], group['prob'])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(recall, precision)
    ax.plot(scores['recall'], scores['precision'], 'o', color='tab:red')
    ax.set_xlabel('recall')
    ax.set_ylabel('precision')
    left, _ = st.columns([3, 2])
    left.pyplot(fig)

def show_features():
    # top features for the selected model
    model_name = st.selectbox('Model', list(THRESHOLDS), key='features_model')
    st.dataframe(top_features(model_name), hide_index=True)

def show_graph(data, predictions, test):
    # pick a model and one of the test transactions it flagged
    graph = load_graph()
    left, middle, right = st.columns([2, 2, 1])
    model_name = left.selectbox('Model', list(THRESHOLDS), key='graph_model')
    flagged = test[(test['model'] == model_name) & (test['prob'] >= THRESHOLDS[model_name])].copy()

    # most connected first so the graph isnt just two dots
    flagged['degree'] = [graph.degree(tx) for tx in flagged['txId']]
    flagged = flagged.sort_values('degree', ascending=False).head(50)
    tx = middle.selectbox('Transaction', flagged['txId'])
    hops = right.selectbox('Hops', [1, 2], index=1)

    # draw the transactions within the hops
    neighborhood = nx.ego_graph(graph, tx, radius=hops)
    labels = data.set_index('txId')['label']
    colors = {1: 'tab:red', 0: 'tab:blue', -1: 'lightgray'}
    fig, ax = plt.subplots(figsize=(12, 7))
    pos = nx.spring_layout(neighborhood, seed=SEED)
    nx.draw_networkx_edges(neighborhood, pos, ax=ax, edge_color='#bbbbbb')
    nx.draw_networkx_nodes(neighborhood, pos, ax=ax, node_color=[colors[labels[n]] for n in neighborhood], node_size=[300 if n == tx else 90 for n in neighborhood], edgecolors=['black' if n == tx else 'none' for n in neighborhood])
    ax.axis('off')
    st.pyplot(fig)

    # list the neighbors with their label and prob
    hops_away = nx.single_source_shortest_path_length(neighborhood, tx)
    probs = predictions[predictions['model'] == model_name].set_index('txId')['prob']
    neighbors = pd.DataFrame({'txId': list(hops_away), 'hop': list(hops_away.values())})
    neighbors['label'] = neighbors['txId'].map(labels).map({1: 'illicit', 0: 'licit', -1: 'unknown'})
    neighbors['prob'] = neighbors['txId'].map(probs).round(4)
    st.dataframe(neighbors.sort_values('hop'), hide_index=True)

def main():
    # use the full width of the screen
    st.set_page_config(page_title='Crypto Financial Crime Detection', layout='wide')

    # load the data and pred
    data = load_data()
    predictions = predict_all()
    test = predictions[(predictions['label'] >= 0) & (predictions['time_step'] > VAL_END)]
    st.title('Crypto Financial Crime Detection')
    data_tab, results_tab, threshold_tab, features_tab, graph_tab = st.tabs(['Data', 'Results', 'Threshold', 'Features', 'Graph'])

    with data_tab:
        show_data(data)
    with results_tab:
        show_results(test)
    with threshold_tab:
        show_threshold(test)
    with features_tab:
        show_features()
    with graph_tab:
        show_graph(data, predictions, test)

if __name__ == "__main__":
    main()