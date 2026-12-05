import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, confusion_matrix, precision_recall_curve

from src.graph_data import TRAIN_END, VAL_END
from app.load import THRESHOLDS, load_data, predict_all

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
    # count the labelled transactions per time step
    labelled = data[data['label'] >= 0]
    counts = pd.crosstab(labelled['time_step'], labelled['label'])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(counts.index, counts[0], label='licit')
    ax.bar(counts.index, counts[1], bottom=counts[0], label='illicit', color='tab:red')
    ax.axvline(TRAIN_END + 0.5, color='grey', linestyle='--', linewidth=1)
    ax.axvline(VAL_END + 0.5, color='grey', linestyle='--', linewidth=1)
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

def main():
    # load the data and pred
    data = load_data()
    predictions = predict_all()
    test = predictions[(predictions['label'] >= 0) & (predictions['time_step'] > VAL_END)]
    st.title('Crypto Financial Crime Detection')
    data_tab, results_tab, threshold_tab = st.tabs(['Data', 'Results', 'Threshold'])

    with data_tab:
        show_data(data)
    with results_tab:
        show_results(test)
    with threshold_tab:
        show_threshold(test)

if __name__ == "__main__":
    main()