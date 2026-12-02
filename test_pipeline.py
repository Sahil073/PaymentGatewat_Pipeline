"""Regression checks for the synthetic pipeline and its dashboard."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from data import select_features
from explain import attention_text


ROOT = Path(__file__).resolve().parent


class PipelineTest(unittest.TestCase):
    def test_feature_selection_uses_only_training_rows(self):
        frame = pd.DataFrame({"training_signal": [1, 2, np.nan, np.nan],
                              "future_signal": [np.nan, 1, 2, 3]})
        selected = select_features(frame, [], np.array([True, True, False, False]), max_numeric=1)
        self.assertEqual(selected, ["training_signal"])

    def test_attention_chooses_neighbors_within_each_entity(self):
        result = attention_text(
            ["card1", "DeviceInfo"], np.array([[0.1, 0.9], [1.0, 0.0]]),
            np.array([[2, 1], [3, -1]]), np.log1p([[60, 300], [120, 0]]),
        )
        self.assertIn("card: highest-attention match was 5.0 minutes earlier", result)
        self.assertIn("device: highest-attention match was 2.0 minutes earlier", result)

    def test_synthetic_pipeline_and_dashboard(self):
        with tempfile.TemporaryDirectory() as work:
            subprocess.run([sys.executable, str(ROOT / "run_all.py"), "--synthetic", "--quick"],
                           cwd=work, check=True, timeout=300)
            results = Path(work) / "results"
            summary = pd.read_csv(results / "delay_summary.csv")
            self.assertEqual(set(summary.model), {"tabular_xgb", "graph_xgb", "temporal_gnn"})
            self.assertEqual(set(summary.delay), {0, 3, 7, 14})
            self.assertEqual(len(summary), 12)
            self.assertTrue(np.isfinite(summary.pr_auc_mean).all())
            drift = pd.read_csv(results / "drift_retrain_comparison.csv")
            self.assertEqual(set(drift.strategy), {"fixed", "drift_triggered"})
            self.assertTrue(drift.groupby("strategy").pr_auc.count().gt(0).all())
            explanations = json.loads((results / "explanations.json").read_text(encoding="utf-8"))
            self.assertTrue(all(row["shap_reason"] and row["attention_reason"] for row in explanations))
            self.assertEqual(len(explanations), 20)

            original_dir = Path.cwd()
            try:
                os.chdir(work)
                app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertTrue(app.warning)
                self.assertEqual(len(app.metric), 4)
                for page in ("Label delay", "Drift", "Explanations"):
                    with self.subTest(page=page):
                        app.sidebar.radio[0].set_value(page).run(timeout=30)
                        self.assertFalse(app.exception)
                        self.assertFalse(app.error)
                self.assertEqual(len(app.selectbox[0].options), 20)
                app.selectbox[0].select_index(1).run(timeout=30)
                self.assertFalse(app.exception)
            finally:
                os.chdir(original_dir)


if __name__ == "__main__":
    unittest.main()
