# crypto-financial-crime-detection
Detecting Illicit Bitcoin Transactions in the Elliptic Dataset using baseline models and graph models

## Repository Structure
```
|--app/
|  |--load.py
|  |--main.py
|--data/
|  |-- raw/
|  |-- processed/
|--reports/figures
|--results/
|--src/
|  |--config.py
|  |--data_loader.py
|  |--exploratory_data_analysis.py
|  |--baseline_models.py
|  |--graph_data.py
|  |--graph_sage.py
|  |--experiments.py
|  |--data_cleaning.py
|  |--data_transformation.py  
|  |--feature_selection.py
|  |--feature_extraction.py
|  |--feature_evaluation.py
|  |--tune.py
|  |--calibration.py
|  |--summarize.py
|--requirements.txt
|--README.md
```

## Setup

**Requirements:** Python 3.13

```bash
git clone https://github.com/mahfuzmahi/crypto-financial-crime-detection.git
cd crypto-financial-crime-detection

py -3.13 -m venv .venv
.venv\Scripts\activate          #Windows
# source .venv/bin/activate     #macOS / Linux

pip install -r requirements.txt
```

## Data
1. Download the dataset from Kaggle <https://www.kaggle.com/datasets/ellipticco/elliptic-data-set>
2. Put all three files (elliptic_txs_features.csv, elliptic_txs_classes.csv, elliptic_txs_edgelist.csv) into data/raw

## How to Run
Run from the **repository root** as a module (`python -m ...`) in this order:
```
python -m src.data_loader

python -m src.data_cleaning
python -m src.data_transformation
python -m src.feature_selection
python -m src.feature_extraction
python -m src.feature_evaluation

python -m src.exploratory_data_analysis

python -m src.baseline_models

python -m src.graph_data --features local
python -m src.graph_data --features all

python -m src.graph_sage --features local --seed 1      #repeat with --seed 2 and --seed 3
python -m src.graph_sage --features all --seed 1        #repeat with --seed 2 and --seed 3

python -m src.experiments --features local --seed 1     #GraphSAGE embeddings + Random Forest
python -m src.experiments --features all --seed 1
```
The preprocessing scripts are the analysis for Assignment 3, the models in Section 4 still use all 93 or 165 features
### Ablations 
`--tag` adds a suffix to the output file names so runs don't overwrite each other
```
python -m src.graph_sage --features local --seed 2525235 --tag reference
python -m src.graph_sage --features local --seed 2525235 --norm none --tag no_bn
python -m src.graph_sage --features local --seed 2525235 --dropout 0 --tag no_dropout
python -m src.graph_sage --features local --seed 2525235 --wd 0 --tag no_wd
python -m src.graph_sage --features local --seed 2525235 --patience 300 --tag no_earlystop
```
Other options: `--layers`, `--aggr {mean,max}`, `--hidden`, `--lr`, `--epochs`, `--scaler {quantile,standard}`, `--clip`, `--no-class-weights`, `--no-edges`. Run `python -m src.graph_sage --help` for the full list

### Hyperparameter Tuning (validation only)
Optuna TPE search over layers, hidden units, dropout, learning rate, weight decay, aggregator and normalization (BatchNorm / LayerNorm / none).
Each trial trains on steps 1-29 and is scored by validation PR-AUC (steps 30-34); the test set is never evaluated. The study is saved to `results/optuna_graphsage_{features}.db`, so re-running the same command resumes it.
```
caffeinate -i python -m src.tune --features local --trials 50
caffeinate -i python -m src.tune --features all --trials 50
python -m src.tune --features all --summary-only      #rebuild tables/plot from the saved study
```
The tuner prints the final commands with the best settings. Run them for 3 seeds, then summarize:
```
python -m src.graph_sage --features all --seed 1 <best flags> --tag tuned --save-model   #repeat for seeds 2 and 3
python -m src.summarize --features all --tag tuned
```

### Calibration
Every full run (not `--val-only`) fits temperature scaling, Platt scaling and isotonic regression on the validation logits, picks one by 5-fold CV Brier score on validation (simplest method within 2% of the best), and reports all of them on test in the same single evaluation. `--no-calibration` turns it off.
`--save-model` writes the weights plus the chosen calibrator and threshold to `results/models/` for the Streamlit demo and GNNExplainer.

### Streamlit App
Build the graph first if you haven't, then run from the **repository root**:
```
python -m src.graph_data --features all
python -m streamlit run app/main.py
```
Random Forest and HistGradientBoosting are trained on steps 1-29 when the app opens and their thresholds are picked on validation, GraphSAGE is loaded from `results/models/graphsage_all_s3_tuned`

## Outputs
Results are saved in the following locations:
```
data/processed/train_split.csv, test_split.csv
results/feature_descriptive_stats.csv, graph_summary.csv, *_stats.csv
reports/figures/01_* ... 11_*
results/baseline_metrics.csv
results/graphsage_metrics_{features}_s{seed}[_{tag}].csv
results/graphsage_history_{features}_s{seed}[_{tag}].csv
reports/figures/12_*
reports/figures/13_*
results/experiment_rf_embeddings_{features}_s{seed}.csv
results/graphsage_calibration_{features}_s{seed}[_{tag}].csv
reports/figures/14_* (reliability diagrams)
results/tuning_trials_graphsage_{features}.csv, tuning_best_graphsage_{features}.json, tuning_by_{norm,aggr,layers}_graphsage_{features}.csv
reports/figures/15_* (tuning history)
results/summary_graphsage_{features}_{tag}.csv, summary_calibration_{features}_{tag}.csv
results/models/graphsage_{run}.pt + .json
data/processed/cleaning
data/processed/aligned/transformation, selection, extraction
```
## Additional Materials
Some files that provide more details about our data and analysis have also been added.

The `statistics/` folder contains the full data dictionary, descriptive statistics and correlation matrix.

All distribution plots can be found in `reports/figures/Appendix_Distributions.pdf`.
