# Streaming, Drift-Aware Fraud Detection

Team 721’s IEEE-CIS fraud detection project. We replay transactions in time order, compare three fraud models, and see what happens when fraud labels arrive late or transaction patterns change. The runner writes the experiment results to CSV and JSON. Streamlit reads those files so the team can explore the results without training again.

## How the pipeline fits together

![Pipeline architecture from IEEE-CIS and synthetic inputs through time-ordered features, three models, experiments, results, and Streamlit](docs/images/pipeline.svg)

1. **Prepare the data.** Join the optional identity file on `TransactionID`, sort by `TransactionDT`, and set aside the later part of the timeline. The cutoff is 67% of the elapsed time span. Category encodings, numeric feature selection, and GNN scaling use the initial training period.
2. **Fit three models.** Tabular XGBoost uses transaction features. Graph XGBoost adds counts of recent activity and time since last activity across card, address, purchaser email domain, and device. The temporal GNN looks at up to eight prior transactions per entity from the past seven days. The graph inputs do not use neighbor fraud labels.
3. **Replay with delayed labels.** The code scores successive weekly blocks and retrains at their boundaries. It repeats the replay with 0-, 3-, 7-, and 14-day delays on the same test timeline. At retraining time, a label is eligible if its transaction time plus the simulated delay is at or before the boundary.
4. **Check drift and explain scores.** A separate replay injects a shift and compares fixed-model and drift-triggered retraining. The drift signal is PSI (Population Stability Index) on model scores and selected features and does not need labels. TreeSHAP explains scores from the initial graph XGBoost model. With the GNN enabled, the dashboard also shows the highest-attention prior match within each entity type.

![Label-delay timeline showing a transaction, its label eligibility after the simulated delay, and the next scoring block](docs/images/label-delay.svg)

## 1. Set up Python

Use Python 3.11 or 3.12, Git, and a desktop terminal. Open a terminal in the folder where you want the checkout.

**Windows PowerShell**

```powershell
git clone https://github.com/Sahil073/PaymentGatewat_Pipeline.git
cd PaymentGatewat_Pipeline
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you installed Python 3.11, use `py -3.11` in the venv command. The commands below use the venv’s Python directly, so PowerShell does not need to run an activation script.

**macOS or Linux**

```bash
git clone https://github.com/Sahil073/PaymentGatewat_Pipeline.git
cd PaymentGatewat_Pipeline
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Use `python3.11` if that is your installed interpreter. Run everything below from the checkout root, where `run_all.py` and `app.py` live.

## 2. Download IEEE-CIS and place the files

Sign in to Kaggle, accept the competition rules, and download the data. Extract `train_transaction.csv` and `train_identity.csv` from the archive. The transaction file is required. The identity file is optional in the loader, but use both for the team’s shared runs so you have the same device data. The competition’s `test_*.csv` files and submission template are unnecessary because the runner makes a chronological holdout from the labeled training transactions. [IEEE-CIS data](https://www.kaggle.com/competitions/ieee-fraud-detection/data) · [Competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules)

Put the extracted files directly in `data/ieee-cis/`, or pass the directory where you already keep them. Keep the dataset and generated results out of Git.

```text
PaymentGatewat_Pipeline/
├── data/
│   └── ieee-cis/
│       ├── train_transaction.csv
│       └── train_identity.csv
├── docs/images/           # Architecture and replay diagrams
├── app.py                 # Streamlit dashboard
├── run_all.py             # Experiment entry point
├── requirements.txt
├── test_pipeline.py
└── results/               # Created by the runner
```

## 3. Run the experiments

Start with the two XGBoost models on IEEE-CIS. On real data, `--quick` keeps all rows and reduces training iterations and the number of seeds.

| Run | Windows PowerShell | macOS or Linux |
| --- | --- | --- |
| IEEE-CIS quick check | `.\.venv\Scripts\python.exe run_all.py --data-dir data/ieee-cis --quick --skip-gnn` | `python run_all.py --data-dir data/ieee-cis --quick --skip-gnn` |
| IEEE-CIS full XGBoost comparison | `.\.venv\Scripts\python.exe run_all.py --data-dir data/ieee-cis --skip-gnn` | `python run_all.py --data-dir data/ieee-cis --skip-gnn` |
| IEEE-CIS full run with the GNN | `.\.venv\Scripts\python.exe run_all.py --data-dir data/ieee-cis` | `python run_all.py --data-dir data/ieee-cis` |
| Synthetic smoke test | `.\.venv\Scripts\python.exe run_all.py --synthetic --quick` | `python run_all.py --synthetic --quick` |

If your data is elsewhere, pass the directory containing the CSVs, for example `--data-dir "D:\Datasets\IEEE CIS"`. Use `--seed 0` to spell out the default. Full runs use three seeds and repeat training across weeks and delay settings. The current GNN runs on CPU, so start with XGBoost on a laptop and allow extra time and memory for the full GNN replay.

Each default run writes to `results/` and replaces files with the same names. Copy that directory before changing run settings if you want to keep the previous results. The runner also accepts `--output-dir` for archived outputs. The dashboard opens the default `results/` directory from the current working directory.

## 4. Open the dashboard and collect the metrics

After the runner prints where it wrote the results, use the command for your operating system. Open the local URL that Streamlit prints.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

```bash
python -m streamlit run app.py
```

The dashboard has four pages. **Overview** shows the dataset summary and zero-delay metrics. **Label delay** shows average precision across the four delays. **Drift** shows the injected shift, detection lag, and retraining comparison. **Explanations** shows the transactions that the initial graph XGBoost model ranked highest.

| File in `results/` | What to use it for |
| --- | --- |
| `data_summary.json` | Check the row count, fraud rate, test size, and whether the input was synthetic. |
| `model_metrics_delay0.csv` | Compare zero-delay average precision, precision, recall, and F1. Precision, recall, and F1 use a top-1% alert budget. The table uses the first seed. |
| `leakage_check.csv` | Compare the tabular baseline under chronological and shuffled splits. Use the chronological replay for the main comparison. |
| `delay_summary.csv` and `delay_runs.csv` | Collect aggregate and per-seed results for every delay. The degradation ratio is average precision at a given delay divided by average precision at zero delay for the same seed. The bootstrap interval uses the first seed. |
| `drift_detection_summary.json` and `drift_weekly_injected.csv` | Check when the injected shift was detected and how often the monitor flagged the pre-shift period. |
| `drift_retrain_comparison.csv` and `drift_retrain_events.csv` | Compare weekly model performance and see when the adaptive model retrained. |
| `explanations.json` | Inspect TreeSHAP reasons and optional temporal GNN context for high-scoring transactions. |

The CSV column `pr_auc` reports scikit-learn average precision. When sharing results, include the Git commit, seed, run flags, and `data_summary.json` beside the CSVs so the team can reproduce the comparison.

## If a run gets stuck

- **Python or a package is missing.** Run the venv’s Python from the setup section and install `requirements.txt` with that same interpreter. On macOS or Linux, check that the venv is active.
- **`train_transaction.csv` is missing.** Check for an extra directory created during extraction. `--data-dir` should point directly at the extracted CSVs.
- **The dashboard says there are no results.** Check that the runner finished and that you started Streamlit from the checkout root. If you used `--output-dir`, copy the run you want to display into `results/`.
- **The GNN run is slow or runs out of memory.** Start with `--quick --skip-gnn`. The quick IEEE-CIS run still reads the full dataset.
- **You want to check the installation without Kaggle data.** Run `python -m unittest -v test_pipeline` (use `.\.venv\Scripts\python.exe` on Windows). It runs a synthetic replay and opens all four dashboard pages in Streamlit’s test harness.

## Code map

| Responsibility | Files |
| --- | --- |
| Setup and experiment orchestration | `config.py`, `run_all.py` |
| Data loading, time split, and features | `data.py`, `graph.py`, `synthetic.py` |
| Models, delayed labels, and scoring | `models.py`, `gnn.py`, `delay.py`, `metrics.py` |
| Drift, explanations, and dashboard | `drift.py`, `explain.py`, `app.py` |

IEEE-CIS has fraud labels but no chargeback arrival dates, so the delay experiment uses fixed simulated delays. The drift experiment deliberately changes selected inputs to test the monitor. Entity matches are proxies based on the available columns. Treat synthetic runs as software checks and report research metrics from the IEEE-CIS run.
