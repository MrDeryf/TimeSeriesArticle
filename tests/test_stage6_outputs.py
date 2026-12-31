from pathlib import Path
import json
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
COMPARISON_DIR = RESULTS_DIR / "comparison"
FINAL_DIR = RESULTS_DIR / "final"
FIGURES_DIR = FINAL_DIR / "figures"

MODEL_ORDER = [
    "ARIMA",
    "SARIMA_5",
    "SARIMA_21",
    "MLP",
    "LightGBM",
    "LSTM",
    "GRU",
    "Chronos-3",
]

EXPECTED_TABLES = {
    "final_model_scorecard.csv",
    "final_group_leaders.csv",
    "final_ticker_model_comparison.csv",
    "protocol_summary.csv",
    "recursive_vs_walk_forward_summary.csv",
    "quality_financial_rank_correlation.csv",
}

EXPECTED_FIGURES = {
    "predictive_vs_financial_scatter.png",
    "final_scorecard_heatmap.png",
    "best_predictive_vs_financial_matrix.png",
    "protocol_effect_rmse_vs_raroi.png",
    "exposure_diagnostics.png",
    "robustness_dashboard.png",
}


class Stage6FinalReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorecard = pd.read_csv(FINAL_DIR / "final_model_scorecard.csv")
        cls.leaders = pd.read_csv(FINAL_DIR / "final_group_leaders.csv")
        cls.ticker_comparison = pd.read_csv(
            FINAL_DIR / "final_ticker_model_comparison.csv"
        )
        cls.protocol_summary = pd.read_csv(FINAL_DIR / "protocol_summary.csv")
        cls.rw_summary = pd.read_csv(
            FINAL_DIR / "recursive_vs_walk_forward_summary.csv"
        )
        cls.quality_correlation = pd.read_csv(
            FINAL_DIR / "quality_financial_rank_correlation.csv"
        )
        cls.report_text = (FINAL_DIR / "final_report.md").read_text(
            encoding="utf-8"
        )
        cls.conclusions_text = (
            FINAL_DIR / "final_conclusions.txt"
        ).read_text(encoding="utf-8")

        cls.normalized = pd.read_csv(
            COMPARISON_DIR / "normalized_model_results.csv"
        )
        cls.leaderboard = pd.read_csv(
            COMPARISON_DIR / "model_leaderboard.csv"
        )
        cls.best_models = pd.read_csv(
            COMPARISON_DIR / "best_model_by_ticker.csv"
        )
        cls.mode_pairs = pd.read_csv(
            COMPARISON_DIR / "recursive_vs_walk_forward.csv"
        )
        cls.bootstrap = pd.read_csv(
            COMPARISON_DIR / "block_bootstrap_comparisons.csv"
        )
        cls.metrics = pd.read_csv(
            RESULTS_DIR / "risk_adjusted_metrics_all.csv"
        )
        cls.risk_summary = pd.read_csv(
            RESULTS_DIR / "risk_model_summary.csv"
        )

    def test_output_inventory_schemas_and_completeness(self):
        self.assertEqual(
            {path.name for path in FINAL_DIR.iterdir() if path.is_file()},
            EXPECTED_TABLES | {"final_report.md", "final_conclusions.txt"},
        )
        self.assertEqual(
            {path.name for path in FIGURES_DIR.iterdir() if path.is_file()},
            EXPECTED_FIGURES,
        )
        for name in EXPECTED_FIGURES:
            path = FIGURES_DIR / name
            self.assertGreater(path.stat().st_size, 5000)
            with path.open("rb") as handle:
                self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")

        self.assertEqual(self.scorecard.shape, (30, 32))
        self.assertEqual(self.leaders.shape, (6, 11))
        self.assertEqual(self.ticker_comparison.shape, (18, 22))
        self.assertEqual(self.protocol_summary.shape, (6, 23))
        self.assertEqual(self.rw_summary.shape, (14, 19))
        self.assertEqual(self.quality_correlation.shape, (6, 6))

        self.assertEqual(
            self.scorecard.duplicated(["dataset", "protocol", "model"]).sum(),
            0,
        )
        self.assertEqual(
            self.leaders.duplicated(["dataset", "protocol"]).sum(), 0
        )
        self.assertEqual(
            self.ticker_comparison.duplicated(
                ["dataset", "ticker", "protocol"]
            ).sum(),
            0,
        )
        self.assertEqual(
            self.protocol_summary.duplicated(["dataset", "protocol"]).sum(),
            0,
        )
        self.assertEqual(
            self.rw_summary.duplicated(["dataset", "model"]).sum(), 0
        )
        self.assertEqual(
            self.quality_correlation.duplicated(
                ["dataset", "protocol"]
            ).sum(),
            0,
        )

        self.assertEqual(
            self.scorecard["protocol"].value_counts().to_dict(),
            {"recursive": 14, "walk_forward": 14, "zero_shot": 2},
        )
        self.assertEqual(
            self.scorecard["dataset"].value_counts().to_dict(),
            {"car": 15, "sneakers": 15},
        )
        self.assertEqual(
            self.scorecard["model"].value_counts().to_dict(),
            {
                "ARIMA": 4,
                "SARIMA_5": 4,
                "SARIMA_21": 4,
                "MLP": 4,
                "LightGBM": 4,
                "LSTM": 4,
                "GRU": 4,
                "Chronos-3": 2,
            },
        )

        for frame in [
            self.scorecard,
            self.leaders,
            self.ticker_comparison,
            self.protocol_summary,
            self.rw_summary,
        ]:
            self.assertFalse(frame.isna().any().any())
        zero_shot_quality = self.quality_correlation[
            self.quality_correlation["protocol"] == "zero_shot"
        ]
        self.assertEqual(len(zero_shot_quality), 2)
        self.assertTrue(
            zero_shot_quality[
                ["spearman_rmse_vs_RAROI", "spearman_rmse_vs_relative_return"]
            ]
            .isna()
            .all()
            .all()
        )
        defined_quality = self.quality_correlation[
            self.quality_correlation["protocol"] != "zero_shot"
        ]
        self.assertFalse(
            defined_quality[
                ["spearman_rmse_vs_RAROI", "spearman_rmse_vs_relative_return"]
            ]
            .isna()
            .any()
            .any()
        )

    def test_scorecard_matches_canonical_sources(self):
        keys = ["dataset", "protocol", "model"]
        merged_pred = self.scorecard.merge(
            self.leaderboard,
            on=keys,
            suffixes=("_scorecard", "_leaderboard"),
            validate="one_to_one",
        )
        self.assertEqual(len(merged_pred), 30)
        for column in [
            "mean_rmse",
            "mean_relative_rmse",
            "median_relative_rmse",
            "mean_improvement_pct",
            "baseline_beat_rate",
            "mean_rank",
            "mean_train_time_s",
            "median_inference_time_s",
        ]:
            np.testing.assert_allclose(
                merged_pred[f"{column}_scorecard"],
                merged_pred[f"{column}_leaderboard"],
                rtol=1e-12,
                atol=1e-15,
            )
        self.assertTrue(
            (
                merged_pred["model_family_scorecard"]
                == merged_pred["model_family_leaderboard"]
            ).all()
        )
        self.assertTrue(
            (
                merged_pred["tickers_count_scorecard"]
                == merged_pred["tickers_count_leaderboard"]
            ).all()
        )

        merged_fin = self.scorecard.merge(
            self.risk_summary,
            on=keys,
            suffixes=("_scorecard", "_risk"),
            validate="one_to_one",
        )
        self.assertEqual(len(merged_fin), 30)
        for column in [
            "mean_relative_return",
            "median_relative_return",
            "mean_ann_return",
            "mean_volatility_ann",
            "mean_sharpe",
            "mean_sortino",
            "mean_calmar",
            "mean_hit_rate",
            "mean_VaR95_hist",
            "mean_CVaR95_hist",
            "mean_RAROI",
            "mean_RAROC",
        ]:
            np.testing.assert_allclose(
                merged_fin[f"{column}_scorecard"],
                merged_fin[f"{column}_risk"],
                rtol=1e-12,
                atol=1e-15,
            )

        metrics_extra = self.metrics.assign(
            constant_sign=(
                (self.metrics["long_share"] == 1.0)
                | (self.metrics["short_share"] == 1.0)
            ).astype(float),
            abs_beta=self.metrics["beta_vs_asset"].abs(),
        )
        expected_exposure = metrics_extra.groupby(keys, as_index=False).agg(
            expected_constant_sign_share=("constant_sign", "mean"),
            expected_mean_long_share=("long_share", "mean"),
            expected_mean_short_share=("short_share", "mean"),
            expected_mean_abs_beta=("abs_beta", "mean"),
        )
        merged_exposure = self.scorecard.merge(
            expected_exposure, on=keys, validate="one_to_one"
        )
        for column in [
            "constant_sign_share",
            "mean_long_share",
            "mean_short_share",
            "mean_abs_beta",
        ]:
            np.testing.assert_allclose(
                merged_exposure[column],
                merged_exposure[f"expected_{column}"],
                rtol=1e-12,
                atol=1e-15,
            )

        expected_predictive_rank = self.scorecard.groupby(
            ["dataset", "protocol"]
        )["mean_relative_rmse"].rank(ascending=True, method="min")
        expected_financial_rank = self.scorecard.groupby(
            ["dataset", "protocol"]
        )["mean_RAROI"].rank(ascending=False, method="min")
        np.testing.assert_allclose(
            self.scorecard["predictive_rank"],
            expected_predictive_rank,
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            self.scorecard["financial_rank"],
            expected_financial_rank,
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            self.scorecard["rank_shift_financial_minus_predictive"],
            self.scorecard["financial_rank"]
            - self.scorecard["predictive_rank"],
            rtol=0.0,
            atol=1e-12,
        )

        for _, leader in self.leaders.iterrows():
            subset = self.scorecard[
                (self.scorecard["dataset"] == leader["dataset"])
                & (self.scorecard["protocol"] == leader["protocol"])
            ]
            self.assertEqual(leader["models_compared"], len(subset))
            expected_pred = subset.sort_values(
                ["mean_relative_rmse", "model"], ascending=[True, True]
            ).iloc[0]
            expected_fin = subset.sort_values(
                ["mean_RAROI", "model"], ascending=[False, True]
            ).iloc[0]
            self.assertEqual(
                leader["best_predictive_model"], expected_pred["model"]
            )
            self.assertAlmostEqual(
                leader["best_predictive_rmse_ratio"],
                expected_pred["mean_relative_rmse"],
                places=12,
            )
            self.assertAlmostEqual(
                leader["best_predictive_improvement_pct"],
                expected_pred["mean_improvement_pct"],
                places=12,
            )
            self.assertAlmostEqual(
                leader["best_predictive_baseline_beat_rate"],
                expected_pred["baseline_beat_rate"],
                places=12,
            )
            self.assertEqual(
                leader["best_financial_model"], expected_fin["model"]
            )
            self.assertAlmostEqual(
                leader["best_financial_mean_RAROI"],
                expected_fin["mean_RAROI"],
                places=12,
            )
            self.assertAlmostEqual(
                leader["best_financial_mean_relative_return"],
                expected_fin["mean_relative_return"],
                places=12,
            )
            self.assertAlmostEqual(
                leader["best_financial_mean_sharpe"],
                expected_fin["mean_sharpe"],
                places=12,
            )

    def test_ticker_comparison_ties_and_selection(self):
        self.assertEqual(
            self.ticker_comparison["protocol"].value_counts().to_dict(),
            {"recursive": 6, "walk_forward": 6, "zero_shot": 6},
        )
        for _, row in self.ticker_comparison.iterrows():
            dataset, ticker, protocol = (
                row["dataset"],
                row["ticker"],
                row["protocol"],
            )
            pred_subset = self.best_models[
                (self.best_models["dataset"] == dataset)
                & (self.best_models["ticker"] == ticker)
                & (self.best_models["protocol"] == protocol)
            ]
            self.assertEqual(len(pred_subset), 1)
            pred = pred_subset.iloc[0]
            group = self.metrics[
                (self.metrics["dataset"] == dataset)
                & (self.metrics["ticker"] == ticker)
                & (self.metrics["protocol"] == protocol)
            ]
            self.assertEqual(len(group), 7 if protocol != "zero_shot" else 1)
            self.assertEqual(row["days"], int(group["days"].iloc[0]))

            self.assertEqual(row["best_predictive_model"], pred["model"])
            self.assertAlmostEqual(
                row["best_predictive_rmse_ratio"], pred["rmse_ratio"], places=12
            )
            self.assertAlmostEqual(
                row["best_predictive_improvement_pct"],
                pred["rmse_improvement_pct"],
                places=12,
            )
            pred_metric = group[group["model"] == pred["model"]]
            self.assertEqual(len(pred_metric), 1)
            pred_metric = pred_metric.iloc[0]
            self.assertAlmostEqual(
                row["best_predictive_RAROI"],
                pred_metric["RAROI"],
                places=12,
            )
            self.assertAlmostEqual(
                row["best_predictive_relative_return"],
                pred_metric["relative_return"],
                places=12,
            )

            best_raroi = float(group["RAROI"].max())
            tied = group[
                np.isclose(group["RAROI"], best_raroi, rtol=0.0, atol=1e-12)
            ].copy()
            tied["_order"] = tied["model"].map(
                {model: index for index, model in enumerate(MODEL_ORDER)}
            )
            tied = tied.sort_values(["_order", "model"])
            selected = tied.iloc[0]
            self.assertEqual(row["best_financial_model"], selected["model"])
            self.assertEqual(row["best_financial_tie_count"], len(tied))
            self.assertEqual(
                row["best_financial_tied_models"],
                ", ".join(tied["model"].tolist()),
            )
            self.assertAlmostEqual(
                row["best_financial_RAROI"], selected["RAROI"], places=12
            )
            self.assertAlmostEqual(
                row["best_financial_relative_return"],
                selected["relative_return"],
                places=12,
            )
            self.assertAlmostEqual(
                row["best_financial_sharpe"], selected["sharpe"], places=12
            )
            self.assertAlmostEqual(
                row["best_financial_hit_rate"], selected["hit_rate"], places=12
            )
            self.assertAlmostEqual(
                row["best_financial_long_share"],
                selected["long_share"],
                places=12,
            )
            self.assertAlmostEqual(
                row["best_financial_short_share"],
                selected["short_share"],
                places=12,
            )
            expected_constant = bool(
                (selected["long_share"] == 1.0)
                or (selected["short_share"] == 1.0)
            )
            self.assertEqual(
                bool(row["best_financial_constant_sign"]), expected_constant
            )
            expected_in_tie = pred["model"] in set(tied["model"])
            self.assertEqual(
                bool(row["best_predictive_in_financial_tie"]),
                expected_in_tie,
            )
            expected_match = pred["model"] == selected["model"]
            self.assertEqual(bool(row["selected_models_match"]), expected_match)
            if expected_match:
                expected_status = "same_selected"
            elif expected_in_tie:
                expected_status = "in_financial_tie"
            else:
                expected_status = "different"
            self.assertEqual(row["comparison_status"], expected_status)

        self.assertEqual(
            self.ticker_comparison["comparison_status"].value_counts().to_dict(),
            {"same_selected": 10, "in_financial_tie": 1, "different": 7},
        )
        trained = self.ticker_comparison[
            self.ticker_comparison["protocol"] != "zero_shot"
        ]
        self.assertEqual(
            trained["comparison_status"].value_counts().to_dict(),
            {"same_selected": 4, "in_financial_tie": 1, "different": 7},
        )
        zero_shot = self.ticker_comparison[
            self.ticker_comparison["protocol"] == "zero_shot"
        ]
        self.assertTrue(zero_shot["selected_models_match"].all())
        self.assertEqual(
            int((self.ticker_comparison["best_financial_tie_count"] > 1).sum()),
            4,
        )

    def test_protocol_summaries_and_shifts(self):
        bootstrap = self.bootstrap.assign(
            stable=(self.bootstrap["ci95_low"] > 0.0)
            | (self.bootstrap["ci95_high"] < 0.0)
        )
        for _, row in self.protocol_summary.iterrows():
            dataset, protocol = row["dataset"], row["protocol"]
            normalized_subset = self.normalized[
                (self.normalized["dataset"] == dataset)
                & (self.normalized["protocol"] == protocol)
            ]
            metric_subset = self.metrics[
                (self.metrics["dataset"] == dataset)
                & (self.metrics["protocol"] == protocol)
            ]
            boot_subset = bootstrap[
                (bootstrap["dataset"] == dataset)
                & (bootstrap["protocol"] == protocol)
            ]
            self.assertEqual(
                row["n_model_ticker_series"], len(normalized_subset)
            )
            self.assertEqual(row["n_tickers"], normalized_subset["ticker"].nunique())
            self.assertEqual(row["n_models"], normalized_subset["model"].nunique())
            self.assertAlmostEqual(
                row["mean_rmse_ratio"],
                normalized_subset["rmse_ratio"].mean(),
                places=12,
            )
            self.assertAlmostEqual(
                row["median_rmse_ratio"],
                normalized_subset["rmse_ratio"].median(),
                places=12,
            )
            self.assertAlmostEqual(
                row["mean_improvement_pct"],
                normalized_subset["rmse_improvement_pct"].mean(),
                places=12,
            )
            self.assertAlmostEqual(
                row["baseline_beat_share"],
                normalized_subset["beats_baseline"].mean(),
                places=12,
            )
            self.assertEqual(row["bootstrap_pairs"], len(boot_subset))
            self.assertEqual(
                row["stable_bootstrap_pairs"], int(boot_subset["stable"].sum())
            )
            self.assertAlmostEqual(
                row["stable_bootstrap_share"],
                boot_subset["stable"].mean() if len(boot_subset) else np.nan,
                places=12,
            )
            for summary_column, metric_column in [
                ("mean_relative_return", "relative_return"),
                ("median_relative_return", "relative_return"),
                ("mean_ann_return", "ann_return"),
                ("mean_sharpe", "sharpe"),
                ("mean_RAROI", "RAROI"),
                ("median_RAROI", "RAROI"),
                ("mean_RAROC", "RAROC"),
                ("mean_hit_rate", "hit_rate"),
                ("mean_turnover_total", "turnover_total"),
                ("mean_op_costs", "op_costs"),
            ]:
                expected = (
                    metric_subset[metric_column].median()
                    if summary_column.startswith("median_")
                    else metric_subset[metric_column].mean()
                )
                self.assertAlmostEqual(row[summary_column], expected, places=12)
            constant_share = float(
                (
                    (metric_subset["long_share"] == 1.0)
                    | (metric_subset["short_share"] == 1.0)
                ).mean()
            )
            self.assertAlmostEqual(
                row["constant_sign_share"], constant_share, places=12
            )

        self.assertEqual(self.protocol_summary["bootstrap_pairs"].sum(), 342)
        self.assertEqual(
            self.protocol_summary["stable_bootstrap_pairs"].sum(), 105
        )

        rec_ratio = (
            self.normalized[self.normalized["protocol"] == "recursive"]
            .set_index(["dataset", "ticker", "model"])["rmse_ratio"]
            .rename("recursive_rmse_ratio")
        )
        wf_ratio = (
            self.normalized[self.normalized["protocol"] == "walk_forward"]
            .set_index(["dataset", "ticker", "model"])["rmse_ratio"]
            .rename("walk_forward_rmse_ratio")
        )
        rec_fin = (
            self.metrics[self.metrics["protocol"] == "recursive"]
            .set_index(["dataset", "ticker", "model"])[
                ["RAROI", "relative_return", "turnover_total"]
            ]
            .add_suffix("_recursive")
        )
        wf_fin = (
            self.metrics[self.metrics["protocol"] == "walk_forward"]
            .set_index(["dataset", "ticker", "model"])[
                ["RAROI", "relative_return", "turnover_total"]
            ]
            .add_suffix("_walk_forward")
        )
        pairs = (
            self.mode_pairs[["dataset", "ticker", "model", "rmse_change_pct"]]
            .join(rec_ratio, on=["dataset", "ticker", "model"])
            .join(wf_ratio, on=["dataset", "ticker", "model"])
            .join(rec_fin, on=["dataset", "ticker", "model"])
            .join(wf_fin, on=["dataset", "ticker", "model"])
        )
        self.assertEqual(len(pairs), 42)
        pairs["walk_forward_rmse_better"] = (
            pairs["walk_forward_rmse_ratio"] < pairs["recursive_rmse_ratio"]
        ).astype(int)
        pairs["recursive_RAROI_better"] = (
            pairs["RAROI_recursive"] > pairs["RAROI_walk_forward"]
        ).astype(int)
        pairs["walk_forward_RAROI_better"] = (
            pairs["RAROI_walk_forward"] > pairs["RAROI_recursive"]
        ).astype(int)
        pairs["delta_RAROI"] = (
            pairs["RAROI_walk_forward"] - pairs["RAROI_recursive"]
        )
        pairs["delta_relative_return"] = (
            pairs["relative_return_walk_forward"]
            - pairs["relative_return_recursive"]
        )
        pairs["delta_turnover"] = (
            pairs["turnover_total_walk_forward"]
            - pairs["turnover_total_recursive"]
        )
        expected_rw = pairs.groupby(["dataset", "model"], as_index=False).agg(
            tickers_count=("ticker", "nunique"),
            mean_recursive_rmse_ratio=("recursive_rmse_ratio", "mean"),
            mean_walk_forward_rmse_ratio=("walk_forward_rmse_ratio", "mean"),
            mean_raw_rmse_change_pct=("rmse_change_pct", "mean"),
            walk_forward_rmse_better_count=("walk_forward_rmse_better", "sum"),
            mean_RAROI_recursive=("RAROI_recursive", "mean"),
            mean_RAROI_walk_forward=("RAROI_walk_forward", "mean"),
            mean_delta_RAROI=("delta_RAROI", "mean"),
            recursive_RAROI_better_count=("recursive_RAROI_better", "sum"),
            walk_forward_RAROI_better_count=("walk_forward_RAROI_better", "sum"),
            mean_relative_return_recursive=(
                "relative_return_recursive",
                "mean",
            ),
            mean_relative_return_walk_forward=(
                "relative_return_walk_forward",
                "mean",
            ),
            mean_delta_relative_return=("delta_relative_return", "mean"),
            mean_turnover_recursive=("turnover_total_recursive", "mean"),
            mean_turnover_walk_forward=(
                "turnover_total_walk_forward",
                "mean",
            ),
            mean_delta_turnover=("delta_turnover", "mean"),
        )
        expected_rw["mean_rmse_ratio_change"] = (
            expected_rw["mean_walk_forward_rmse_ratio"]
            - expected_rw["mean_recursive_rmse_ratio"]
        )
        merged_rw = self.rw_summary.merge(
            expected_rw,
            on=["dataset", "model"],
            suffixes=("_saved", "_expected"),
            validate="one_to_one",
        )
        self.assertEqual(len(merged_rw), 14)
        for column in [
            "tickers_count",
            "mean_recursive_rmse_ratio",
            "mean_walk_forward_rmse_ratio",
            "mean_raw_rmse_change_pct",
            "walk_forward_rmse_better_count",
            "mean_RAROI_recursive",
            "mean_RAROI_walk_forward",
            "mean_delta_RAROI",
            "recursive_RAROI_better_count",
            "walk_forward_RAROI_better_count",
            "mean_relative_return_recursive",
            "mean_relative_return_walk_forward",
            "mean_delta_relative_return",
            "mean_turnover_recursive",
            "mean_turnover_walk_forward",
            "mean_delta_turnover",
            "mean_rmse_ratio_change",
        ]:
            np.testing.assert_allclose(
                merged_rw[f"{column}_saved"],
                merged_rw[f"{column}_expected"],
                rtol=1e-12,
                atol=1e-12,
            )
        self.assertEqual(
            self.rw_summary["walk_forward_rmse_better_count"].sum(), 14
        )
        self.assertEqual(
            self.rw_summary["recursive_RAROI_better_count"].sum(), 22
        )
        self.assertEqual(
            self.rw_summary["walk_forward_RAROI_better_count"].sum(), 14
        )

    def test_quality_correlation_and_report_consistency(self):
        for _, row in self.quality_correlation.iterrows():
            subset = self.scorecard[
                (self.scorecard["dataset"] == row["dataset"])
                & (self.scorecard["protocol"] == row["protocol"])
            ]
            self.assertEqual(row["n_models"], len(subset))
            self.assertEqual(
                bool(row["correlation_defined"]), len(subset) > 1
            )
            if len(subset) > 1:
                self.assertAlmostEqual(
                    row["spearman_rmse_vs_RAROI"],
                    subset["mean_relative_rmse"].corr(
                        subset["mean_RAROI"], method="spearman"
                    ),
                    places=12,
                )
                self.assertAlmostEqual(
                    row["spearman_rmse_vs_relative_return"],
                    subset["mean_relative_rmse"].corr(
                        subset["mean_relative_return"], method="spearman"
                    ),
                    places=12,
                )
            else:
                self.assertTrue(np.isnan(row["spearman_rmse_vs_RAROI"]))
                self.assertTrue(
                    np.isnan(row["spearman_rmse_vs_relative_return"])
                )

        beat_rows = int(self.normalized["beats_baseline"].sum())
        stable_pairs = int(
            (
                (self.bootstrap["ci95_low"] > 0.0)
                | (self.bootstrap["ci95_high"] < 0.0)
            ).sum()
        )
        baseline = self.bootstrap[
            (self.bootstrap["model_a"] == "Zero baseline")
            | (self.bootstrap["model_b"] == "Zero baseline")
        ]
        stable_baseline = baseline[
            (baseline["ci95_low"] > 0.0) | (baseline["ci95_high"] < 0.0)
        ]
        model_better = int(
            (
                (
                    (stable_baseline["model_a"] == "Zero baseline")
                    & (stable_baseline["ci95_low"] > 0.0)
                )
                | (
                    (stable_baseline["model_b"] == "Zero baseline")
                    & (stable_baseline["ci95_high"] < 0.0)
                )
            ).sum()
        )
        baseline_better = int(len(stable_baseline) - model_better)

        self.assertIn("# Итоговый отчёт", self.report_text)
        for section in range(1, 9):
            self.assertIn(f"## {section}.", self.report_text)
        self.assertIn("90 прогнозных строк", self.report_text)
        self.assertIn("90 финансовых строк", self.report_text)
        self.assertIn("30 группам", self.report_text)
        self.assertIn(f"{self.metrics['RAROI'].median():.3f}", self.report_text)
        self.assertIn(
            f"устойчивое различие MSE найдено в {stable_pairs} из "
            f"{len(self.bootstrap)} пар",
            self.report_text,
        )
        self.assertIn(
            f"модель устойчиво лучше baseline в {model_better}, "
            f"а baseline лучше модели в {baseline_better}",
            self.report_text,
        )
        self.assertIn(
            f"Индивидуально нулевой прогноз превзошли {beat_rows} из "
            f"{len(self.normalized)} строк",
            self.report_text,
        )
        self.assertIn(
            f"в целом только {beat_rows} из {len(self.normalized)} строк "
            "превзошли нулевой прогноз",
            self.conclusions_text,
        )
        for label in [
            "совпадает",
            "входит в топ-связку",
            "отличается",
        ]:
            self.assertIn(label, self.report_text)
        self.assertIn(
            "нельзя использовать как самостоятельное доказательство "
            "качества прогноза",
            self.report_text.lower(),
        )
        self.assertNotIn("NaN", self.report_text)

        self.assertIn("ИТОГОВЫЕ ВЫВОДЫ", self.conclusions_text)
        self.assertIn("1. Прогнозное качество:", self.conclusions_text)
        self.assertIn("7. Главный вывод:", self.conclusions_text)
        self.assertIn(
            f"модель устойчиво лучше в {model_better}, "
            f"baseline лучше модели в {baseline_better}",
            self.conclusions_text,
        )
        self.assertIn(
            "финансовые метрики направленной стратегии нельзя считать "
            "доказательством прогнозного преимущества",
            self.conclusions_text.lower(),
        )

    def test_notebook_execution_metadata(self):
        nb = json.loads(
            (REPO_ROOT / "final_report.ipynb").read_text(encoding="utf-8")
        )
        code_cells = [
            cell for cell in nb["cells"] if cell["cell_type"] == "code"
        ]
        self.assertEqual(len(nb["cells"]), 19)
        self.assertEqual(len(code_cells), 12)
        self.assertEqual(
            [cell.get("execution_count") for cell in code_cells],
            list(range(1, len(code_cells) + 1)),
        )
        self.assertEqual(
            len({cell["id"] for cell in nb["cells"]}),
            len(nb["cells"]),
        )
        png_cells = 0
        for index, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            compile("".join(cell["source"]), f"cell {index}", "exec")
            outputs = cell.get("outputs", [])
            self.assertFalse(
                any(output.get("output_type") == "error" for output in outputs)
            )
            self.assertFalse(
                any(
                    output.get("output_type") == "stream"
                    and output.get("name") == "stderr"
                    for output in outputs
                )
            )
            if any(
                "image/png" in output.get("data", {})
                for output in outputs
                if output.get("output_type") == "display_data"
            ):
                png_cells += 1
        self.assertEqual(png_cells, 6)


if __name__ == "__main__":
    unittest.main()
