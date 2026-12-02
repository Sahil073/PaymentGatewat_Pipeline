# Payment gateway fraud detection pipeline

This project replays timestamped transactions to compare tabular XGBoost, XGBoost with recent entity activity, and a temporal graph neural network. It measures the impact of delayed fraud labels and simulates drift-triggered retraining.

## Run the synthetic demo

From the repository root, with Python 3.11 or newer and its virtual environment activated:

```sh
python -m pip install -r requirements.txt
python run_all.py --synthetic --quick
python -m streamlit run app.py
```

The dashboard reads the generated `results/` directory. The quick experiment uses 6,000 synthetic transactions, one seed, and shorter model training. Synthetic results demonstrate the pipeline. For an IEEE-CIS replay, pass `--data-dir PATH` containing `train_transaction.csv` and optionally `train_identity.csv`. Use `--skip-gnn` to run just the two XGBoost models.

Run the regression and dashboard smoke tests with `python -m unittest -v test_pipeline`.
