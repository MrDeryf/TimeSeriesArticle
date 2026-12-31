from pathlib import Path
import json
import unittest

import joblib
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "car": {
        "file": "car_data_preprocessed.csv",
        "tickers": ["Volkswagen", "Renault", "Li Auto", "NIO"],
    },
    "sneakers": {
        "file": "sneakers_data_preprocessed.csv",
        "tickers": ["Nike", "Puma"],
    },
}

CALENDAR_COLS = [
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "day_of_year",
    "week_of_year",
    "is_month_start",
    "is_month_end",
    "is_quarter_start",
    "is_quarter_end",
    "is_year_start",
    "is_year_end",
    "is_friday",
    "is_monday",
]

LIGHTGBM_GRID = {
    (n_estimators, num_leaves, learning_rate)
    for n_estimators in [200, 400]
    for num_leaves in [15, 31]
    for learning_rate in [0.03, 0.05]
}


def ticker_features(ticker):
    target = f"{ticker}_target"
    features = [f"{target}_lag{i}" for i in range(1, 11)]
    for window in [5, 10, 20, 50]:
        for stat in ["mean", "std", "min", "max"]:
            features.append(f"{target}_rolling_{stat}_{window}")
    return features + CALENDAR_COLS


class Stage3OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {
            "lightgbm": pd.read_csv(
                REPO_ROOT / "results" / "lightgbm_results_all.csv"
            ),
            "recurrent": pd.read_csv(
                REPO_ROOT / "results" / "recurrent_results_all.csv"
            ),
            "chronos3": pd.read_csv(
                REPO_ROOT / "results" / "chronos3_results_all.csv"
            ),
        }
        cls.predictions = {
            "lightgbm": pd.read_csv(
                REPO_ROOT / "results" / "lightgbm_predictions_all.csv",
                parse_dates=["Date"],
            ),
            "recurrent": pd.read_csv(
                REPO_ROOT / "results" / "recurrent_predictions_all.csv",
                parse_dates=["Date"],
            ),
            "chronos3": pd.read_csv(
                REPO_ROOT / "results" / "chronos3_predictions_all.csv",
                parse_dates=["Date"],
            ),
        }
        cls.data = {
            dataset: pd.read_csv(
                REPO_ROOT / "Data" / cfg["file"],
                parse_dates=["Date"],
                index_col="Date",
            )
            for dataset, cfg in DATASETS.items()
        }

    def test_results_and_prediction_shapes(self):
        expected_rows = {"lightgbm": 12, "recurrent": 24, "chronos3": 6}
        expected_pred_rows = {
            "lightgbm": 5884,
            "recurrent": 11768,
            "chronos3": 2942,
        }
        for name in ["lightgbm", "recurrent", "chronos3"]:
            self.assertEqual(len(self.results[name]), expected_rows[name])
            self.assertEqual(len(self.predictions[name]), expected_pred_rows[name])
            self.assertEqual(
                set(self.results[name]["source_file"]),
                {f"{name}_results_all.csv"},
            )

        self.assertEqual(
            set(self.results["lightgbm"]["protocol"]),
            {"recursive", "walk_forward"},
        )
        self.assertEqual(
            set(self.results["recurrent"]["protocol"]),
            {"recursive", "walk_forward"},
        )
        self.assertEqual(set(self.results["recurrent"]["model"]), {"LSTM", "GRU"})
        self.assertEqual(set(self.results["chronos3"]["protocol"]), {"zero_shot"})
        self.assertEqual(
            set(self.results["chronos3"]["model_id"]),
            {"amazon/chronos-3-tiny"},
        )

        self.assertTrue(
            self.results["lightgbm"]
            .groupby(["dataset", "ticker"])
            .size()
            .eq(2)
            .all()
        )
        self.assertTrue(
            self.results["recurrent"]
            .groupby(["dataset", "ticker", "model"])
            .size()
            .eq(2)
            .all()
        )
        self.assertTrue(
            self.results["chronos3"].groupby(["dataset", "ticker"]).size().eq(1).all()
        )

        rnn_alias = pd.read_csv(REPO_ROOT / "results" / "recurrent_results.csv")
        pd.testing.assert_frame_equal(rnn_alias, self.results["recurrent"])

        for dataset in DATASETS:
            for name in ["lightgbm", "recurrent", "chronos3"]:
                alias = pd.read_csv(
                    REPO_ROOT / "results" / f"{name}_results_{dataset}.csv"
                )
                pd.testing.assert_frame_equal(
                    alias.reset_index(drop=True),
                    self.results[name][self.results[name]["dataset"] == dataset]
                    .reset_index(drop=True),
                )

        for result in self.results.values():
            self.assertTrue(
                np.isfinite(
                    result[
                        [
                            "mae",
                            "rmse",
                            "smape",
                            "directional_accuracy",
                            "baseline_mae",
                            "baseline_rmse",
                            "rmse_improvement_pct",
                        ]
                    ].to_numpy()
                ).all()
            )

    def test_predictions_match_targets_and_metrics(self):
        for name in ["lightgbm", "recurrent", "chronos3"]:
            preds = self.predictions[name]
            result = self.results[name]
            self.assertTrue(
                np.isfinite(preds[["actual", "predicted"]].to_numpy()).all()
            )

            for _, row in result.iterrows():
                subset = preds[
                    (preds["dataset"] == row["dataset"])
                    & (preds["ticker"] == row["ticker"])
                    & (preds["model"] == row["model"])
                    & (preds["protocol"] == row["protocol"])
                ]
                self.assertGreater(len(subset), 0)
                actual = subset["actual"].to_numpy()
                predicted = subset["predicted"].to_numpy()
                self.assertAlmostEqual(
                    row["mae"], float(np.mean(np.abs(actual - predicted))), places=9
                )
                self.assertAlmostEqual(
                    row["rmse"],
                    float(np.sqrt(np.mean((actual - predicted) ** 2))),
                    places=9,
                )
                baseline_rmse = float(np.sqrt(np.mean(actual**2)))
                self.assertAlmostEqual(
                    row["baseline_rmse"], baseline_rmse, places=9
                )
                self.assertAlmostEqual(
                    row["rmse_improvement_pct"],
                    (1 - row["rmse"] / baseline_rmse) * 100,
                    delta=1e-6,
                )

            for (dataset, ticker), group in preds.groupby(["dataset", "ticker"]):
                expected = (
                    self.data[dataset]
                    .loc[group["Date"], f"{ticker}_target"]
                    .to_numpy()
                )
                np.testing.assert_allclose(group["actual"].to_numpy(), expected)

    def test_per_ticker_split_dates_and_files(self):
        for dataset, cfg in DATASETS.items():
            frame = self.data[dataset]
            for ticker in cfg["tickers"]:
                features = [f"{ticker}_target"] + ticker_features(ticker)
                valid = frame[features].dropna()
                n = len(valid)
                train_end = int(n * 0.7)
                val_end = train_end + int(n * 0.15)
                expected_index = valid.index[val_end:]
                safe_ticker = f"{dataset}_{ticker.replace(' ', '_')}"

                for name, models, protocols in [
                    ("lightgbm", ["LightGBM"], ["recursive", "walk_forward"]),
                    ("recurrent", ["LSTM", "GRU"], ["recursive", "walk_forward"]),
                    ("chronos3", ["Chronos-3"], ["zero_shot"]),
                ]:
                    preds = self.predictions[name]
                    for model in models:
                        for protocol in protocols:
                            subset = preds[
                                (preds["dataset"] == dataset)
                                & (preds["ticker"] == ticker)
                                & (preds["model"] == model)
                                & (preds["protocol"] == protocol)
                            ]
                            self.assertEqual(len(subset), len(expected_index))
                            np.testing.assert_array_equal(
                                subset["Date"].to_numpy(),
                                expected_index.to_numpy(),
                            )

                for prefix in ["lightgbm", "chronos3"]:
                    path = (
                        REPO_ROOT
                        / "results"
                        / f"{prefix}_predictions_{safe_ticker}.csv"
                    )
                    self.assertTrue(path.exists(), path)
                for prefix in ["lstm", "gru"]:
                    path = (
                        REPO_ROOT
                        / "results"
                        / f"{prefix}_predictions_{safe_ticker}.csv"
                    )
                    self.assertTrue(path.exists(), path)

    def test_lightgbm_artifacts(self):
        for _, row in self.results["lightgbm"].iterrows():
            params = json.loads(row["best_params"])
            key = (
                params["n_estimators"],
                params["num_leaves"],
                params["learning_rate"],
            )
            self.assertIn(key, LIGHTGBM_GRID)
            self.assertEqual(row["n_features"], 40)

            safe_ticker = f"{row['dataset']}_{row['ticker'].replace(' ', '_')}"
            model_path = REPO_ROOT / "models" / f"lightgbm_{safe_ticker}.txt"
            self.assertTrue(model_path.exists() and model_path.stat().st_size > 0)
            importance = pd.read_csv(
                REPO_ROOT / "results" / f"lightgbm_importance_{safe_ticker}.csv"
            )
            self.assertEqual(len(importance), 40)
            self.assertEqual(
                set(importance["feature"]), set(ticker_features(row["ticker"]))
            )
            self.assertTrue(importance["importance"].is_monotonic_decreasing)

    def test_rnn_artifacts_and_scalers(self):
        recurrent = self.results["recurrent"]
        for _, row in recurrent[recurrent["protocol"] == "recursive"].iterrows():
            dataset, ticker, model_type = (
                row["dataset"],
                row["ticker"],
                row["model"],
            )
            frame = self.data[dataset]
            target = f"{ticker}_target"
            valid = frame[[target] + ticker_features(ticker)].dropna()
            n = len(valid)
            train_val = valid[target].iloc[: int(n * 0.7) + int(n * 0.15)].to_numpy()
            safe_ticker = f"{dataset}_{ticker.replace(' ', '_')}"
            prefix = model_type.lower()

            scaler = joblib.load(
                REPO_ROOT / "models" / f"{prefix}_{safe_ticker}_scaler.pkl"
            )
            self.assertAlmostEqual(scaler.mean_[0], train_val.mean(), places=12)
            self.assertAlmostEqual(
                scaler.scale_[0], train_val.std(ddof=0), places=12
            )

            payload = torch.load(
                REPO_ROOT / "models" / f"{prefix}_{safe_ticker}.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(payload["model_type"], model_type)
            self.assertEqual(payload["lookback"], 50)
            self.assertEqual(payload["hidden_size"], 64)
            self.assertEqual(payload["num_layers"], 2)
            self.assertAlmostEqual(payload["dropout"], 0.2)
            self.assertEqual(payload["best_epoch"], int(row["best_epoch"]))
            self.assertGreater(len(payload["state_dict"]), 0)

    def test_chronos_quantiles(self):
        preds = self.predictions["chronos3"]
        self.assertTrue({"q10", "q90"}.issubset(preds.columns))
        self.assertTrue(
            np.isfinite(preds[["q10", "q90"]].to_numpy()).all()
        )
        self.assertTrue(
            (preds["q10"].to_numpy() <= preds["predicted"].to_numpy() + 1e-12).all()
        )
        self.assertTrue(
            (preds["predicted"].to_numpy() <= preds["q90"].to_numpy() + 1e-12).all()
        )


if __name__ == "__main__":
    unittest.main()
