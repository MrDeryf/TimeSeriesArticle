from pathlib import Path
import json
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPARISON_DIR = REPO_ROOT / "results" / "comparison"
FIGURES_DIR = COMPARISON_DIR / "figures"

DATASETS = {
    "car": ["Volkswagen", "Renault", "Li Auto", "NIO"],
    "sneakers": ["Nike", "Puma"],
}

EXPECTED_TEST_SIZES = {
    "Volkswagen": 601,
    "Renault": 606,
    "Li Auto": 234,
    "NIO": 305,
    "Nike": 595,
    "Puma": 601,
}

EXPECTED_MODELS = {
    "ARIMA",
    "SARIMA_5",
    "SARIMA_21",
    "MLP",
    "LightGBM",
    "LSTM",
    "GRU",
    "Chronos-3",
}


class ComparisonOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normalized = pd.read_csv(
            COMPARISON_DIR / "normalized_model_results.csv"
        )
        cls.leaderboard = pd.read_csv(
            COMPARISON_DIR / "model_leaderboard.csv"
        )
        cls.best = pd.read_csv(COMPARISON_DIR / "best_model_by_ticker.csv")
        cls.mode = pd.read_csv(
            COMPARISON_DIR / "recursive_vs_walk_forward.csv"
        )
        cls.metrics = pd.read_csv(
            COMPARISON_DIR / "metrics_recomputed_from_predictions.csv",
            parse_dates=["start_date", "end_date"],
        )
        cls.check = pd.read_csv(
            COMPARISON_DIR / "summary_vs_predictions_check.csv"
        )
        cls.coverage = pd.read_csv(
            COMPARISON_DIR / "prediction_test_coverage.csv",
            parse_dates=[
                "start_date",
                "end_date",
                "test_start",
                "test_end",
            ],
        )
        cls.bootstrap = pd.read_csv(
            COMPARISON_DIR / "block_bootstrap_comparisons.csv"
        )
        cls.bootstrap_sensitivity = pd.read_csv(
            COMPARISON_DIR / "bootstrap_block_sensitivity.csv"
        )
        cls.split = pd.read_csv(
            COMPARISON_DIR / "test_split_information.csv",
            parse_dates=["test_start", "test_end"],
        )
        cls.supplementary = pd.read_csv(
            COMPARISON_DIR / "supplementary_experiments.csv"
        )
        cls.predictions = {
            "arima": pd.read_csv(
                REPO_ROOT / "results" / "arima_predictions_all.csv",
                parse_dates=["Date"],
            ),
            "lightgbm": pd.read_csv(
                REPO_ROOT / "results" / "lightgbm_predictions_all.csv",
                parse_dates=["Date"],
            ),
            "mlp": pd.read_csv(
                REPO_ROOT / "results" / "mlp_predictions_all.csv",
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

    def test_normalized_results_and_leaderboard(self):
        self.assertEqual(len(self.normalized), 90)
        self.assertEqual(
            set(self.normalized["model"]), EXPECTED_MODELS
        )
        self.assertEqual(set(self.normalized["scope"]), {"main"})
        keys = ["dataset", "ticker", "model", "protocol", "scope"]
        self.assertFalse(self.normalized.duplicated(keys).any())

        expected_counts = {
            "ARIMA": 12,
            "SARIMA_5": 12,
            "SARIMA_21": 12,
            "MLP": 12,
            "LightGBM": 12,
            "LSTM": 12,
            "GRU": 12,
            "Chronos-3": 6,
        }
        self.assertEqual(
            self.normalized["model"].value_counts().to_dict(),
            expected_counts,
        )

        for column in [
            "mae",
            "rmse",
            "baseline_mae",
            "baseline_rmse",
            "rmse_ratio",
            "rmse_improvement_pct",
            "model_family",
            "bias_pred_minus_actual",
            "bias_abs",
        ]:
            self.assertIn(column, self.normalized.columns)
        self.assertTrue(
            np.isfinite(
                self.normalized[
                    [
                        "mae",
                        "rmse",
                        "baseline_rmse",
                        "rmse_ratio",
                        "rmse_improvement_pct",
                        "bias_pred_minus_actual",
                        "bias_abs",
                    ]
                ].to_numpy()
            ).all()
        )
        for column in ["mean_bias", "mean_abs_bias"]:
            self.assertIn(column, self.leaderboard.columns)
            self.assertTrue(self.leaderboard[column].notna().all())

        expected_leaderboard_rows = (
            len(DATASETS) * 2 * 7 + len(DATASETS) * 1
        )
        self.assertEqual(len(self.leaderboard), expected_leaderboard_rows)
        self.assertEqual(
            set(self.leaderboard["protocol"]),
            {"recursive", "walk_forward", "zero_shot"},
        )
        self.assertTrue(
            self.leaderboard[
                [
                    "mean_rmse",
                    "mean_relative_rmse",
                    "mean_improvement_pct",
                    "baseline_beat_rate",
                    "mean_rank",
                ]
            ]
            .notna()
            .all()
            .all()
        )
        self.assertTrue(
            self.leaderboard["baseline_beat_rate"].between(0, 1).all()
        )

        # Воспроизводим агрегаты лидерборда из normalized_model_results.
        comparable = self.normalized[
            self.normalized["protocol"].isin(
                {"recursive", "walk_forward", "zero_shot"}
            )
        ].copy()
        comparable["rmse_rank"] = comparable.groupby(
            ["dataset", "ticker", "protocol"]
        )["rmse"].rank(method="min", ascending=True)
        expected_means = comparable.groupby(
            ["dataset", "protocol", "model"], as_index=False
        ).agg(
            mean_relative_rmse=("rmse_ratio", "mean"),
            mean_improvement_pct=("rmse_improvement_pct", "mean"),
            baseline_beat_rate=("beats_baseline", "mean"),
            mean_rank=("rmse_rank", "mean"),
        )
        merged = self.leaderboard.merge(
            expected_means,
            on=["dataset", "protocol", "model"],
            suffixes=("_saved", "_expected"),
        )
        self.assertEqual(len(merged), len(self.leaderboard))
        for column in [
            "mean_relative_rmse",
            "mean_improvement_pct",
            "baseline_beat_rate",
            "mean_rank",
        ]:
            np.testing.assert_allclose(
                merged[f"{column}_saved"],
                merged[f"{column}_expected"],
                rtol=1e-12,
                atol=1e-12,
            )

        bias_merged = self.normalized.merge(
            self.metrics[
                ["dataset", "ticker", "model", "protocol", "bias_pred_minus_actual"]
            ],
            on=["dataset", "ticker", "model", "protocol"],
            suffixes=("_saved", "_recomputed"),
            validate="one_to_one",
        )
        np.testing.assert_allclose(
            bias_merged["bias_pred_minus_actual_saved"],
            bias_merged["bias_pred_minus_actual_recomputed"],
            rtol=1e-12,
            atol=1e-14,
        )

    def test_best_models_and_protocol_comparison(self):
        self.assertEqual(len(self.best), 18)
        self.assertEqual(
            self.best.groupby(["dataset", "ticker"]).size().eq(3).all(), True
        )
        self.assertTrue(
            self.best.groupby(["dataset", "ticker", "protocol"])
            .size()
            .eq(1)
            .all()
        )
        comparable = self.normalized[
            self.normalized["protocol"].isin(
                {"recursive", "walk_forward", "zero_shot"}
            )
        ]
        for _, row in self.best.iterrows():
            subset = comparable[
                (comparable["dataset"] == row["dataset"])
                & (comparable["ticker"] == row["ticker"])
                & (comparable["protocol"] == row["protocol"])
            ]
            self.assertAlmostEqual(
                row["rmse"], subset["rmse"].min(), places=12
            )

        self.assertEqual(len(self.mode), 42)
        self.assertEqual(
            set(self.mode["model"]),
            {"ARIMA", "SARIMA_5", "SARIMA_21", "MLP", "LightGBM", "LSTM", "GRU"},
        )
        self.assertTrue(
            np.isfinite(
                self.mode[
                    [
                        "recursive_rmse",
                        "walk_forward_rmse",
                        "recursive_time",
                        "walk_forward_time",
                        "walk_forward_minus_recursive_rmse",
                        "rmse_change_pct",
                    ]
                ].to_numpy()
            ).all()
        )
        np.testing.assert_allclose(
            self.mode["walk_forward_minus_recursive_rmse"],
            self.mode["walk_forward_rmse"] - self.mode["recursive_rmse"],
            rtol=1e-12,
            atol=1e-15,
        )

    def test_recomputed_metrics_match_predictions_and_sources(self):
        self.assertEqual(len(self.metrics), 90)
        self.assertEqual(
            self.metrics.duplicated(
                ["dataset", "ticker", "protocol", "model"]
            ).sum(),
            0,
        )
        self.assertEqual(len(self.check), 90)
        self.assertTrue(self.check["prediction_found"].all())
        self.assertTrue(self.check["metrics_match"].all())
        max_rmse_diff = np.max(np.abs(self.check["rmse_difference"]))
        max_mae_diff = np.max(np.abs(self.check["mae_difference"]))
        self.assertLess(max_rmse_diff, 1e-9)
        self.assertLess(max_mae_diff, 1e-9)
        self.assertLess(
            np.max(np.abs(self.check["smape_difference"])), 1e-5
        )
        self.assertLess(
            np.max(
                np.abs(self.check["directional_accuracy_difference"])
            ),
            1e-5,
        )

        for _, row in self.metrics.iterrows():
            if row["model"].startswith(("ARIMA", "SARIMA")):
                source = self.predictions["arima"]
            elif row["model"] == "LightGBM":
                source = self.predictions["lightgbm"]
            elif row["model"] == "MLP":
                source = self.predictions["mlp"]
            elif row["model"] in {"LSTM", "GRU"}:
                source = self.predictions["recurrent"]
            else:
                source = self.predictions["chronos3"]
            subset = source[
                (source["dataset"] == row["dataset"])
                & (source["ticker"] == row["ticker"])
                & (source["model"] == row["model"])
                & (source["protocol"] == row["protocol"])
            ]
            self.assertEqual(len(subset), row["observations"])
            actual = subset["actual"].to_numpy(dtype=float)
            predicted = subset["predicted"].to_numpy(dtype=float)
            self.assertAlmostEqual(
                row["mae"],
                float(np.mean(np.abs(actual - predicted))),
                places=9,
            )
            self.assertAlmostEqual(
                row["rmse"],
                float(np.sqrt(np.mean((actual - predicted) ** 2))),
                places=9,
            )
            self.assertAlmostEqual(
                row["bias_pred_minus_actual"],
                float(np.mean(predicted - actual)),
                places=10,
            )
            self.assertTrue(row["source_files"].endswith("_predictions_all.csv"))

    def test_coverage_and_split_contract(self):
        self.assertEqual(len(self.split), 6)
        self.assertEqual(
            self.split.set_index("ticker")["test_size"].to_dict(),
            EXPECTED_TEST_SIZES,
        )
        for dataset, tickers in DATASETS.items():
            for ticker in tickers:
                row = self.split[
                    (self.split["dataset"] == dataset)
                    & (self.split["ticker"] == ticker)
                ].iloc[0]
                self.assertEqual(
                    row["n_rows"],
                    row["train_size"]
                    + row["val_size"]
                    + row["test_size"],
                )
                self.assertEqual(
                    row["train_size"], int(row["n_rows"] * 0.7)
                )
                self.assertEqual(
                    row["val_size"], int(row["n_rows"] * 0.15)
                )

        self.assertEqual(len(self.coverage), 90)
        self.assertTrue(self.coverage["coverage_complete"].all())
        self.assertTrue(
            np.isclose(self.coverage["coverage_pct"], 100.0).all()
        )
        self.assertTrue(
            np.array_equal(
                self.coverage["start_date"].to_numpy(),
                self.coverage["test_start"].to_numpy(),
            )
        )
        self.assertTrue(
            np.array_equal(
                self.coverage["end_date"].to_numpy(),
                self.coverage["test_end"].to_numpy(),
            )
        )

    def test_bootstrap_and_supplementary_outputs(self):
        self.assertEqual(len(self.bootstrap), 342)
        group_sizes = self.bootstrap.groupby(
            ["dataset", "ticker", "protocol"]
        ).size()
        self.assertEqual(
            set(group_sizes.index.get_level_values("protocol")),
            {"recursive", "walk_forward", "zero_shot"},
        )
        pair_counts = (
            self.bootstrap.groupby("protocol").size().to_dict()
        )
        self.assertEqual(
            pair_counts,
            {"recursive": 168, "walk_forward": 168, "zero_shot": 6},
        )
        self.assertEqual(
            self.bootstrap.duplicated(
                ["dataset", "ticker", "protocol", "model_a", "model_b"]
            ).sum(),
            0,
        )
        self.assertTrue(
            np.isfinite(
                self.bootstrap[
                    [
                        "n_common_dates",
                        "mean_mse_difference_a_minus_b",
                        "ci95_low",
                        "ci95_high",
                        "bootstrap_probability_a_lower_mse",
                    ]
                ].to_numpy()
            ).all()
        )
        self.assertTrue(
            (self.bootstrap["ci95_low"] <= self.bootstrap["ci95_high"]).all()
        )
        self.assertTrue(
            self.bootstrap["n_common_dates"].isin(
                EXPECTED_TEST_SIZES.values()
            ).all()
        )

        for column in [
            "bootstrap_pvalue",
            "bootstrap_pvalue_holm",
            "bootstrap_pvalue_bh",
            "dm_statistic",
            "dm_pvalue",
            "dm_pvalue_holm",
            "dm_pvalue_bh",
            "loss_diff_ar1",
            "loss_diff_ljung_box_pvalue",
        ]:
            self.assertIn(column, self.bootstrap.columns)
        for column in [
            "bootstrap_pvalue",
            "bootstrap_pvalue_holm",
            "bootstrap_pvalue_bh",
            "dm_pvalue",
            "dm_pvalue_holm",
            "dm_pvalue_bh",
            "loss_diff_ljung_box_pvalue",
        ]:
            self.assertTrue(self.bootstrap[column].between(0.0, 1.0).all())
        self.assertTrue((self.bootstrap["bootstrap_n_resamples"] == 2000).all())
        self.assertTrue((self.bootstrap["bootstrap_block_length"] == 10).all())
        self.assertTrue(
            (
                self.bootstrap["bootstrap_pvalue_holm"]
                >= self.bootstrap["bootstrap_pvalue"] - 1e-15
            ).all()
        )
        self.assertTrue(
            (
                self.bootstrap["bootstrap_pvalue_bh"]
                <= self.bootstrap["bootstrap_pvalue_holm"] + 1e-12
            ).all()
        )
        self.assertTrue(
            (
                self.bootstrap["dm_pvalue_bh"]
                <= self.bootstrap["dm_pvalue_holm"] + 1e-12
            ).all()
        )

        for _, row in self.bootstrap.iterrows():
            if row["ci95_high"] < 0:
                self.assertIn(row["model_a"], row["interpretation"])
            elif row["ci95_low"] > 0:
                self.assertIn(row["model_b"], row["interpretation"])
            else:
                self.assertEqual(
                    row["interpretation"],
                    "устойчивое различие не выявлено",
                )

        self.assertEqual(len(self.supplementary), 0)

    def test_bootstrap_block_length_sensitivity_appendix(self):
        sensitivity = self.bootstrap_sensitivity
        self.assertEqual(len(sensitivity), 1026)
        self.assertEqual(
            sensitivity["block_length"].value_counts().to_dict(),
            {5: 342, 10: 342, 20: 342},
        )
        self.assertEqual(
            sensitivity.duplicated(
                ["dataset", "ticker", "protocol", "model_a", "model_b", "block_length"]
            ).sum(),
            0,
        )
        self.assertTrue(sensitivity["ci95_low"].le(sensitivity["ci95_high"]).all())
        self.assertTrue(
            sensitivity["ci_stable_difference"].isin([True, False]).all()
        )
        self.assertTrue((sensitivity["n_bootstrap"] == 500).all())

    def test_figures_and_conclusions(self):
        expected_figures = set()
        for dataset in DATASETS:
            for protocol in ["recursive", "walk_forward", "zero_shot"]:
                expected_figures.add(
                    f"normalized_rmse_{dataset}_{protocol}.png"
                )
                expected_figures.add(
                    f"rmse_improvement_heatmap_{dataset}_{protocol}.png"
                )
            expected_figures.add(f"runtime_vs_quality_{dataset}.png")
        existing = {path.name for path in FIGURES_DIR.glob("*.png")}
        self.assertEqual(existing, expected_figures)
        for name in expected_figures:
            path = FIGURES_DIR / name
            self.assertGreater(path.stat().st_size, 1000)

        conclusions = (
            COMPARISON_DIR / "conclusions_draft.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("СВОДНЫЕ ВЫВОДЫ", conclusions)
        self.assertIn("90 / 90", conclusions)
        self.assertIn("Gradient Boosting", conclusions)

    def test_notebook_execution_metadata(self):
        nb = json.loads(
            (REPO_ROOT / "model_results_comparison.ipynb").read_text(
                encoding="utf-8"
            )
        )
        code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(nb["cells"]), 20)
        self.assertEqual(len(code_cells), 12)
        self.assertEqual(
            [cell.get("execution_count") for cell in code_cells],
            list(range(1, len(code_cells) + 1)),
        )
        for index, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            compile("".join(cell["source"]), f"cell {index}", "exec")
            self.assertFalse(
                any(
                    output.get("output_type") == "error"
                    for output in cell.get("outputs", [])
                )
            )


if __name__ == "__main__":
    unittest.main()
