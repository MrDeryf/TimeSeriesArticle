from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd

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


def ticker_features(ticker):
    target = f"{ticker}_target"
    features = [f"{target}_lag{i}" for i in range(1, 11)]
    for window in [5, 10, 20, 50]:
        for stat in ["mean", "std", "min", "max"]:
            features.append(f"{target}_rolling_{stat}_{window}")
    return features + CALENDAR_COLS


class ModelOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {
            "arima": pd.read_csv(REPO_ROOT / "results" / "arima_results_all.csv"),
            "mlp": pd.read_csv(REPO_ROOT / "results" / "mlp_results_all.csv"),
        }
        cls.predictions = {
            "arima": pd.read_csv(
                REPO_ROOT / "results" / "arima_predictions_all.csv",
                parse_dates=["Date"],
            ),
            "mlp": pd.read_csv(
                REPO_ROOT / "results" / "mlp_predictions_all.csv",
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
        self.assertEqual(len(self.results["arima"]), 36)
        self.assertEqual(len(self.results["mlp"]), 12)
        self.assertEqual(len(self.predictions["arima"]), 17652)
        self.assertEqual(len(self.predictions["mlp"]), 5884)

        for name, result in self.results.items():
            self.assertTrue(
                result.groupby(["dataset", "ticker", "model"])
                .size()
                .eq(2)
                .all()
                if name == "arima"
                else result.groupby(["dataset", "ticker"]).size().eq(2).all()
            )
            self.assertEqual(set(result["protocol"]), {"recursive", "walk_forward"})
            self.assertEqual(set(result["source_file"]), {f"{name}_results_all.csv"})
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
                        ]
                    ].to_numpy()
                ).all()
            )

        for name in ["arima", "mlp"]:
            alias = pd.read_csv(REPO_ROOT / "results" / f"{name}_results.csv")
            pd.testing.assert_frame_equal(alias, self.results[name])

    def test_predictions_match_targets_and_metrics(self):
        for name, result in self.results.items():
            preds = self.predictions[name]
            self.assertTrue(np.isfinite(preds[["actual", "predicted"]].to_numpy()).all())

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
                    row["mae"], float(np.mean(np.abs(actual - predicted))), places=12
                )
                self.assertAlmostEqual(
                    row["rmse"],
                    float(np.sqrt(np.mean((actual - predicted) ** 2))),
                    places=12,
                )

            for (dataset, ticker), group in preds.groupby(["dataset", "ticker"]):
                expected = (
                    self.data[dataset]
                    .loc[group["Date"], f"{ticker}_target"]
                    .to_numpy()
                )
                np.testing.assert_allclose(group["actual"].to_numpy(), expected)

    def test_per_ticker_split_dates(self):
        for name, preds in self.predictions.items():
            model = "ARIMA" if name == "arima" else "MLP"
            for dataset, cfg in DATASETS.items():
                frame = self.data[dataset]
                for ticker in cfg["tickers"]:
                    features = [f"{ticker}_target"] + ticker_features(ticker)
                    valid = frame[features].dropna()
                    n = len(valid)
                    train_end = int(n * 0.7)
                    val_end = train_end + int(n * 0.15)
                    expected_index = valid.index[val_end:]

                    for protocol in ["recursive", "walk_forward"]:
                        subset = preds[
                            (preds["dataset"] == dataset)
                            & (preds["ticker"] == ticker)
                            & (preds["model"] == model)
                            & (preds["protocol"] == protocol)
                        ]
                        self.assertEqual(len(subset), len(expected_index))
                        np.testing.assert_array_equal(
                            subset["Date"].to_numpy(), expected_index.to_numpy()
                        )

    def test_mlp_scalers_fit_on_train_and_validation_only(self):
        for dataset, cfg in DATASETS.items():
            frame = self.data[dataset]
            for ticker in cfg["tickers"]:
                target = f"{ticker}_target"
                features = ticker_features(ticker)
                valid = frame[[target] + features].dropna()
                n = len(valid)
                train_end = int(n * 0.7)
                val_end = train_end + int(n * 0.15)
                train_val = valid.iloc[:val_end]

                safe_ticker = f"{dataset}_{ticker.replace(' ', '_')}"
                scalers = joblib.load(
                    REPO_ROOT / "models" / f"mlp_scalers_{safe_ticker}.pkl"
                )
                self.assertEqual(scalers["features"], features)

                expected_mean = train_val[features].mean().to_numpy()
                expected_scale = train_val[features].std(ddof=0).to_numpy()
                expected_scale = np.where(expected_scale == 0, 1.0, expected_scale)
                np.testing.assert_allclose(
                    scalers["x_scaler"].mean_, expected_mean, rtol=1e-10, atol=1e-12
                )
                np.testing.assert_allclose(
                    scalers["x_scaler"].scale_,
                    expected_scale,
                    rtol=1e-10,
                    atol=1e-12,
                )
                self.assertAlmostEqual(
                    scalers["y_scaler"].mean_[0], train_val[target].mean(), places=12
                )
                self.assertAlmostEqual(
                    scalers["y_scaler"].scale_[0],
                    train_val[target].std(ddof=0),
                    places=12,
                )


if __name__ == "__main__":
    unittest.main()
