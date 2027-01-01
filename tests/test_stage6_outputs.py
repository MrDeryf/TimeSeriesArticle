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
    "ARIMA", "SARIMA_5", "SARIMA_21", "MLP",
    "LightGBM", "LSTM", "GRU", "Chronos-3",
]
KEY_COLUMNS = ["dataset", "ticker", "model", "protocol"]
GROUP_COLUMNS = ["dataset", "protocol", "model"]

EXPECTED_TABLES = {
    "final_model_scorecard.csv",
    "final_group_leaders.csv",
    "final_ticker_model_comparison.csv",
    "protocol_summary.csv",
    "ticker_protocol_summary.csv",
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
        cls.ticker_protocol = pd.read_csv(FINAL_DIR / "ticker_protocol_summary.csv")
        cls.rw_summary = pd.read_csv(
            FINAL_DIR / "recursive_vs_walk_forward_summary.csv"
        )
        cls.quality = pd.read_csv(FINAL_DIR / "quality_financial_rank_correlation.csv")
        cls.report = (FINAL_DIR / "final_report.md").read_text(encoding="utf-8")
        cls.conclusions = (FINAL_DIR / "final_conclusions.txt").read_text(encoding="utf-8")

        cls.normalized = pd.read_csv(COMPARISON_DIR / "normalized_model_results.csv")
        cls.leaderboard = pd.read_csv(COMPARISON_DIR / "model_leaderboard.csv")
        cls.best_models = pd.read_csv(COMPARISON_DIR / "best_model_by_ticker.csv")
        cls.mode_pairs = pd.read_csv(COMPARISON_DIR / "recursive_vs_walk_forward.csv")
        cls.bootstrap = pd.read_csv(COMPARISON_DIR / "block_bootstrap_comparisons.csv")
        cls.metrics = pd.read_csv(RESULTS_DIR / "risk_adjusted_metrics_all.csv")
        cls.risk_summary = pd.read_csv(RESULTS_DIR / "risk_model_summary.csv")
        cls.var_diagnostics = pd.read_csv(RESULTS_DIR / "var_backtest_diagnostics.csv")
        cls.cost_sensitivity = pd.read_csv(RESULTS_DIR / "risk_cost_sensitivity.csv")

    def test_inventory_shapes_and_completeness(self):
        self.assertEqual(
            {p.name for p in FINAL_DIR.iterdir() if p.is_file()},
            EXPECTED_TABLES | {"final_report.md", "final_conclusions.txt"},
        )
        self.assertEqual(
            {p.name for p in FIGURES_DIR.iterdir() if p.is_file()},
            EXPECTED_FIGURES,
        )
        for name in EXPECTED_FIGURES:
            path = FIGURES_DIR / name
            self.assertGreater(path.stat().st_size, 5000)
            with path.open("rb") as handle:
                self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")

        self.assertEqual(self.scorecard.shape, (30, 41))
        self.assertEqual(self.leaders.shape, (6, 14))
        self.assertEqual(self.ticker_comparison.shape, (18, 28))
        self.assertEqual(self.protocol_summary.shape, (6, 38))
        self.assertEqual(self.ticker_protocol.shape, (18, 24))
        self.assertEqual(self.rw_summary.shape, (14, 19))
        self.assertEqual(self.quality.shape, (6, 6))

        for frame, keys in [
            (self.scorecard, GROUP_COLUMNS),
            (self.leaders, ["dataset", "protocol"]),
            (self.ticker_comparison, ["dataset", "ticker", "protocol"]),
            (self.protocol_summary, ["dataset", "protocol"]),
            (self.ticker_protocol, ["dataset", "ticker", "protocol"]),
            (self.rw_summary, ["dataset", "model"]),
            (self.quality, ["dataset", "protocol"]),
        ]:
            self.assertFalse(frame.duplicated(keys).any())

        for frame in [
            self.scorecard, self.leaders, self.ticker_comparison,
            self.protocol_summary, self.ticker_protocol, self.rw_summary,
        ]:
            self.assertFalse(frame.isna().any().any())

        zero_shot = self.quality[self.quality["protocol"] == "zero_shot"]
        self.assertEqual(len(zero_shot), 2)
        self.assertTrue(
            zero_shot[
                ["spearman_rmse_vs_RAROI", "spearman_rmse_vs_relative_return"]
            ].isna().all().all()
        )
        defined = self.quality[self.quality["protocol"] != "zero_shot"]
        self.assertFalse(
            defined[
                ["spearman_rmse_vs_RAROI", "spearman_rmse_vs_relative_return"]
            ].isna().any().any()
        )

        self.assertEqual(len(self.var_diagnostics), 90)
        self.assertEqual(len(self.cost_sensitivity), 540)

    def test_scorecard_matches_sources(self):
        merged_pred = self.scorecard.merge(
            self.leaderboard, on=GROUP_COLUMNS, suffixes=("_score", "_leader")
        )
        self.assertEqual(len(merged_pred), 30)
        for column in [
            "mean_rmse", "mean_relative_rmse", "median_relative_rmse",
            "mean_improvement_pct", "baseline_beat_rate", "mean_rank",
            "mean_bias", "mean_abs_bias", "mean_train_time_s",
            "median_inference_time_s",
        ]:
            np.testing.assert_allclose(
                merged_pred[f"{column}_score"],
                merged_pred[f"{column}_leader"],
                rtol=1e-11, atol=1e-13,
            )

        merged_fin = self.scorecard.merge(
            self.risk_summary, on=GROUP_COLUMNS, suffixes=("_score", "_risk")
        )
        self.assertEqual(len(merged_fin), 30)
        for column in [
            "mean_relative_return", "median_relative_return", "mean_ann_return",
            "mean_total_return_strategy", "mean_max_drawdown",
            "mean_volatility_ann", "mean_sharpe", "mean_sortino", "mean_calmar",
            "mean_hit_rate", "mean_VaR95_hist", "mean_VaR99_hist",
            "mean_CVaR95_hist", "mean_VaR95_forecast", "mean_VaR99_forecast",
            "mean_VaR95_breach_rate", "mean_VaR99_breach_rate",
            "mean_RAROI", "mean_RAROC",
        ]:
            np.testing.assert_allclose(
                merged_fin[f"{column}_score"],
                merged_fin[f"{column}_risk"],
                rtol=1e-11, atol=1e-13,
            )

        exposure = self.metrics.assign(
            constant_sign=(
                (self.metrics["long_share"] == 1.0)
                | (self.metrics["short_share"] == 1.0)
            ).astype(float),
            abs_beta=self.metrics["beta_vs_asset"].abs(),
        ).groupby(GROUP_COLUMNS, as_index=False).agg(
            constant_sign_share=("constant_sign", "mean"),
            mean_long_share=("long_share", "mean"),
            mean_short_share=("short_share", "mean"),
            mean_abs_beta=("abs_beta", "mean"),
        )
        merged_exposure = self.scorecard.merge(
            exposure, on=GROUP_COLUMNS, suffixes=("_saved", "_expected")
        )
        for column in [
            "constant_sign_share", "mean_long_share",
            "mean_short_share", "mean_abs_beta",
        ]:
            np.testing.assert_allclose(
                merged_exposure[f"{column}_saved"],
                merged_exposure[f"{column}_expected"],
                rtol=1e-12, atol=1e-14,
            )

        pred_rank = self.scorecard.groupby(["dataset", "protocol"])[
            "mean_relative_rmse"
        ].rank(ascending=True, method="min")
        fin_rank = self.scorecard.groupby(["dataset", "protocol"])[
            "mean_RAROI"
        ].rank(ascending=False, method="min")
        np.testing.assert_allclose(self.scorecard["predictive_rank"], pred_rank)
        np.testing.assert_allclose(self.scorecard["financial_rank"], fin_rank)
        np.testing.assert_allclose(
            self.scorecard["rank_shift_financial_minus_predictive"],
            self.scorecard["financial_rank"] - self.scorecard["predictive_rank"],
        )

        for _, leader in self.leaders.iterrows():
            subset = self.scorecard[
                (self.scorecard.dataset == leader.dataset)
                & (self.scorecard.protocol == leader.protocol)
            ]
            pred = subset.sort_values(["mean_relative_rmse", "model"]).iloc[0]
            fin = subset.sort_values(["mean_RAROI", "model"], ascending=[False, True]).iloc[0]
            self.assertEqual(leader.best_predictive_model, pred.model)
            self.assertEqual(leader.best_financial_model, fin.model)
            self.assertAlmostEqual(
                leader.best_predictive_rmse_ratio, pred.mean_relative_rmse, places=12
            )
            self.assertAlmostEqual(
                leader.best_financial_mean_RAROI, fin.mean_RAROI, places=12
            )

    def test_ticker_comparison_and_ticker_protocol_summary(self):
        order = {model: i for i, model in enumerate(MODEL_ORDER)}
        for _, row in self.ticker_comparison.iterrows():
            key = dict(
                dataset=row.dataset, ticker=row.ticker, protocol=row.protocol
            )
            group = self.metrics[
                (self.metrics.dataset == row.dataset)
                & (self.metrics.ticker == row.ticker)
                & (self.metrics.protocol == row.protocol)
            ]
            pred = self.best_models[
                (self.best_models.dataset == row.dataset)
                & (self.best_models.ticker == row.ticker)
                & (self.best_models.protocol == row.protocol)
            ].iloc[0]
            best_raroi = group.RAROI.max()
            tied = group[np.isclose(group.RAROI, best_raroi, atol=1e-12)].copy()
            tied["_order"] = tied.model.map(order)
            selected = tied.sort_values(["_order", "model"]).iloc[0]

            self.assertEqual(row.best_predictive_model, pred.model)
            self.assertAlmostEqual(row.best_predictive_rmse_ratio, pred.rmse_ratio, places=12)
            self.assertEqual(row.best_financial_model, selected.model)
            self.assertEqual(row.best_financial_tie_count, len(tied))
            self.assertAlmostEqual(row.best_financial_RAROI, selected.RAROI, places=12)
            self.assertAlmostEqual(
                row.best_financial_max_drawdown, selected.max_drawdown, places=12
            )
            self.assertAlmostEqual(
                row.best_financial_VaR95_forecast, selected.VaR95_forecast, places=12
            )
            self.assertEqual(
                bool(row.selected_models_match), pred.model == selected.model
            )
            self.assertEqual(
                bool(row.best_predictive_in_financial_tie),
                pred.model in set(tied.model),
            )

        expected_tp = self.metrics.assign(
            constant_sign=(
                (self.metrics.long_share == 1.0) | (self.metrics.short_share == 1.0)
            ).astype(int)
        ).groupby(["dataset", "ticker", "protocol"], as_index=False).agg(
            n_models=("model", "nunique"),
            mean_relative_return=("relative_return", "mean"),
            mean_RAROI=("RAROI", "mean"),
            mean_max_drawdown=("max_drawdown", "mean"),
            mean_VaR95_breach_rate=("VaR95_breach_rate", "mean"),
            constant_sign_share=("constant_sign", "mean"),
        )
        tp_merged = self.ticker_protocol.merge(
            expected_tp, on=["dataset", "ticker", "protocol"], suffixes=("", "_expected")
        )
        self.assertEqual(len(tp_merged), 18)
        for column in [
            "n_models", "mean_relative_return", "mean_RAROI",
            "mean_max_drawdown", "mean_VaR95_breach_rate", "constant_sign_share",
        ]:
            np.testing.assert_allclose(
                tp_merged[column], tp_merged[f"{column}_expected"], rtol=1e-11, atol=1e-13
            )

    def test_protocol_and_rw_summaries(self):
        stable = (
            (self.bootstrap.ci95_low > 0) | (self.bootstrap.ci95_high < 0)
        )
        bootstrap = self.bootstrap.assign(stable=stable)
        for _, row in self.protocol_summary.iterrows():
            norm = self.normalized[
                (self.normalized.dataset == row.dataset)
                & (self.normalized.protocol == row.protocol)
            ]
            fin = self.metrics[
                (self.metrics.dataset == row.dataset)
                & (self.metrics.protocol == row.protocol)
            ]
            boot = bootstrap[
                (bootstrap.dataset == row.dataset)
                & (bootstrap.protocol == row.protocol)
            ]
            self.assertEqual(row.n_model_ticker_series, len(norm))
            self.assertEqual(row.bootstrap_pairs, len(boot))
            self.assertEqual(row.stable_bootstrap_pairs, int(boot.stable.sum()))
            self.assertAlmostEqual(row.mean_rmse_ratio, norm.rmse_ratio.mean(), places=12)
            self.assertAlmostEqual(row.mean_abs_bias, norm.bias_abs.mean(), places=12)
            self.assertAlmostEqual(row.mean_RAROI, fin.RAROI.mean(), places=12)
            self.assertAlmostEqual(row.mean_max_drawdown, fin.max_drawdown.mean(), places=12)
            self.assertAlmostEqual(
                row.mean_VaR95_breach_rate, fin.VaR95_breach_rate.mean(), places=12
            )
            self.assertEqual(
                row.bootstrap_holm_significant_pairs,
                int(boot.bootstrap_holm_significant.sum()),
            )
            self.assertEqual(
                row.bootstrap_bh_significant_pairs,
                int(boot.bootstrap_bh_significant.sum()),
            )
            self.assertEqual(
                row.dm_holm_significant_pairs,
                int(boot.dm_holm_significant.sum()),
            )

        self.assertEqual(self.protocol_summary.bootstrap_pairs.sum(), 342)

        rec = self.metrics[self.metrics.protocol == "recursive"].set_index(
            ["dataset", "ticker", "model"]
        )[["RAROI", "relative_return", "turnover_total"]].add_suffix("_rec")
        wf = self.metrics[self.metrics.protocol == "walk_forward"].set_index(
            ["dataset", "ticker", "model"]
        )[["RAROI", "relative_return", "turnover_total"]].add_suffix("_wf")
        ratios = self.normalized.pivot_table(
            index=["dataset", "ticker", "model"], columns="protocol", values="rmse_ratio"
        )
        pairs = self.mode_pairs.join(rec, on=["dataset", "ticker", "model"]).join(
            wf, on=["dataset", "ticker", "model"]
        ).join(ratios[["recursive", "walk_forward"]], on=["dataset", "ticker", "model"])
        pairs["wf_rmse_better"] = (pairs.walk_forward < pairs.recursive).astype(int)
        pairs["rec_raroi_better"] = (pairs.RAROI_rec > pairs.RAROI_wf).astype(int)
        pairs["delta_raroi"] = pairs["RAROI_wf"] - pairs["RAROI_rec"]
        expected = pairs.groupby(["dataset", "model"], as_index=False).agg(
            walk_forward_rmse_better_count=("wf_rmse_better", "sum"),
            recursive_RAROI_better_count=("rec_raroi_better", "sum"),
            mean_delta_RAROI=("delta_raroi", "mean"),
        )
        merged = self.rw_summary.merge(
            expected,
            on=["dataset", "model"],
            suffixes=("_saved", "_expected"),
        )
        self.assertEqual(len(merged), 14)
        for column in [
            "walk_forward_rmse_better_count",
            "recursive_RAROI_better_count",
            "mean_delta_RAROI",
        ]:
            np.testing.assert_allclose(
                merged[f"{column}_saved"],
                merged[f"{column}_expected"],
                rtol=1e-11, atol=1e-13,
            )

    def test_quality_correlations(self):
        for _, row in self.quality.iterrows():
            subset = self.scorecard[
                (self.scorecard.dataset == row.dataset)
                & (self.scorecard.protocol == row.protocol)
            ]
            self.assertEqual(row.n_models, len(subset))
            if len(subset) > 1:
                self.assertAlmostEqual(
                    row.spearman_rmse_vs_RAROI,
                    subset.mean_relative_rmse.corr(subset.mean_RAROI, method="spearman"),
                    places=12,
                )
            else:
                self.assertTrue(np.isnan(row.spearman_rmse_vs_RAROI))

    def test_report_and_conclusions_are_current(self):
        beat_rows = int(self.normalized.beats_baseline.sum())
        stable = (
            (self.bootstrap.ci95_low > 0) | (self.bootstrap.ci95_high < 0)
        )
        stable_pairs = int(stable.sum())
        baseline = self.bootstrap[
            (self.bootstrap.model_a == "Zero baseline")
            | (self.bootstrap.model_b == "Zero baseline")
        ]
        stable_baseline = baseline[
            (baseline.ci95_low > 0) | (baseline.ci95_high < 0)
        ]
        model_better = int(
            (
                ((stable_baseline.model_a == "Zero baseline") & (stable_baseline.ci95_low > 0))
                | ((stable_baseline.model_b == "Zero baseline") & (stable_baseline.ci95_high < 0))
            ).sum()
        )
        baseline_better = int(len(stable_baseline) - model_better)
        median_raroi = self.metrics.RAROI.median()

        self.assertIn("# Итоговый отчёт", self.report)
        for section in range(1, 9):
            self.assertIn(f"## {section}.", self.report)
        self.assertIn("rolling one-step-ahead", self.report.lower())
        for text in [
            "90 прогнозных строк", "90 финансовых строк", "30 группам",
            f"{median_raroi:.3f}",
            f"устойчивое различие MSE найдено в {stable_pairs} из {len(self.bootstrap)} пар",
            f"модель устойчиво лучше baseline в {model_better}, а baseline лучше модели в {baseline_better}",
            f"Индивидуально нулевой прогноз превзошли {beat_rows} из {len(self.normalized)} строк",
            "простые", "Holm", "Diebold",
            "ticker_protocol_summary.csv", "risk_cost_sensitivity.csv",
            "совпадает", "входит в топ-связку", "отличается",
            "нельзя использовать как самостоятельное доказательство качества прогноза",
        ]:
            self.assertIn(text, self.report, text)
        self.assertNotIn("NaN", self.report)

        self.assertIn("ИТОГОВЫЕ ВЫВОДЫ", self.conclusions)
        self.assertIn("1. Прогнозное качество:", self.conclusions)
        self.assertIn("7. Главный вывод:", self.conclusions)
        self.assertIn(
            f"в целом только {beat_rows} из {len(self.normalized)} строк превзошли нулевой прогноз",
            self.conclusions,
        )
        self.assertIn(
            f"модель устойчиво лучше в {model_better}, baseline лучше модели в {baseline_better}",
            self.conclusions,
        )
        self.assertIn(
            "финансовые метрики направленной стратегии нельзя считать доказательством прогнозного преимущества",
            self.conclusions.lower(),
        )

    def test_notebook_metadata(self):
        nb = json.loads((REPO_ROOT / "final_report.ipynb").read_text(encoding="utf-8"))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(nb["cells"]), 19)
        self.assertEqual(len(code), 12)
        self.assertEqual([c.get("execution_count") for c in code], list(range(1, 13)))
        png_cells = 0
        for index, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            compile("".join(cell["source"]), f"cell {index}", "exec")
            outputs = cell.get("outputs", [])
            self.assertFalse(any(o.get("output_type") == "error" for o in outputs))
            self.assertFalse(
                any(
                    o.get("output_type") == "stream" and o.get("name") == "stderr"
                    for o in outputs
                )
            )
            if any("image/png" in o.get("data", {}) for o in outputs if o.get("output_type") == "display_data"):
                png_cells += 1
        self.assertEqual(png_cells, 6)


if __name__ == "__main__":
    unittest.main()
