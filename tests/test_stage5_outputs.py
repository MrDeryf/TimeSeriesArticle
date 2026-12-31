from pathlib import Path
import json
import unittest

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

TRADING_DAYS = 252
RF_ANNUAL = 0.0
TX_COST = 0.001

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

EXPECTED_CHARTS = {
    "relative_return_by_model.png",
    "equity_curves_recursive.png",
    "equity_curves_walk_forward.png",
    "equity_curves_zero_shot.png",
    "risk_coefficients_vol_beta.png",
    "var_comparison.png",
    "var_distribution_vw_lgbm.png",
    "raroi_vs_raroc_scatter.png",
}


class Stage5RiskOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = pd.read_csv(RESULTS_DIR / "risk_adjusted_metrics_all.csv")
        cls.summary = pd.read_csv(RESULTS_DIR / "risk_model_summary.csv")
        cls.ranks = pd.read_csv(RESULTS_DIR / "risk_rank_comparison.csv")
        files = [
            "arima_predictions_all.csv",
            "mlp_predictions_all.csv",
            "lightgbm_predictions_all.csv",
            "recurrent_predictions_all.csv",
            "chronos3_predictions_all.csv",
        ]
        cls.predictions = pd.concat(
            [pd.read_csv(RESULTS_DIR / name, parse_dates=["Date"]) for name in files],
            ignore_index=True,
        )
        cls._strategy_cache = {}

    @staticmethod
    def _build_group(group):
        group = group.sort_values("Date").copy()
        position = np.sign(group["predicted"].to_numpy(float))
        previous = np.concatenate(([0.0], position[:-1]))
        turnover = np.abs(position - previous)
        actual = group["actual"].to_numpy(float)
        net = position * actual - TX_COST * turnover
        return group, position, previous, turnover, actual, net

    def _strategy(self, key):
        if key not in self._strategy_cache:
            dataset, ticker, model, protocol = key
            subset = self.predictions[
                (self.predictions["dataset"] == dataset)
                & (self.predictions["ticker"] == ticker)
                & (self.predictions["model"] == model)
                & (self.predictions["protocol"] == protocol)
            ]
            self._strategy_cache[key] = self._build_group(subset)
        return self._strategy_cache[key]

    def test_schema_shapes_and_protocol_separation(self):
        self.assertEqual(len(self.metrics), 90)
        self.assertEqual(
            self.metrics.duplicated(
                ["dataset", "ticker", "model", "protocol"]
            ).sum(),
            0,
        )
        self.assertNotIn("forecast_mode", self.metrics.columns)
        self.assertEqual(set(self.metrics["model"]), EXPECTED_MODELS)
        self.assertEqual(
            self.metrics["protocol"].value_counts().to_dict(),
            {"recursive": 42, "walk_forward": 42, "zero_shot": 6},
        )
        self.assertEqual(
            self.metrics["model"].value_counts().to_dict(),
            {
                "ARIMA": 12,
                "SARIMA_5": 12,
                "SARIMA_21": 12,
                "MLP": 12,
                "LightGBM": 12,
                "LSTM": 12,
                "GRU": 12,
                "Chronos-3": 6,
            },
        )
        self.assertEqual(
            self.metrics.set_index("ticker")["days"].groupby(level=0).first().to_dict(),
            EXPECTED_TEST_SIZES,
        )
        required = [
            "total_return_strategy",
            "total_return_buyhold",
            "relative_return",
            "ann_return",
            "ann_return_buyhold",
            "volatility_ann",
            "beta_vs_asset",
            "sharpe",
            "sortino",
            "calmar",
            "hit_rate",
            "long_share",
            "short_share",
            "flat_share",
            "turnover_total",
            "op_costs",
            "VaR95_hist",
            "VaR99_hist",
            "VaR95_param",
            "CVaR95_hist",
            "sigma_residual",
            "VaR95_forecast",
            "rho_risk",
            "RAROI",
            "EL_period",
            "EC_capital_99",
            "RAROC",
        ]
        for column in required:
            self.assertIn(column, self.metrics.columns)
        self.assertTrue(
            np.isfinite(self.metrics[required].to_numpy(float)).all()
        )
        np.testing.assert_allclose(
            self.metrics["long_share"]
            + self.metrics["short_share"]
            + self.metrics["flat_share"],
            1.0,
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            self.metrics["op_costs"],
            TX_COST * self.metrics["turnover_total"],
            rtol=1e-12,
            atol=1e-15,
        )

    def test_strategy_timing_returns_costs_and_exposure(self):
        for _, row in self.metrics.iterrows():
            key = (
                row["dataset"],
                row["ticker"],
                row["model"],
                row["protocol"],
            )
            _, position, previous, turnover, actual, net = self._strategy(key)
            self.assertTrue((position != 0).all())
            self.assertEqual(len(net), row["days"])
            self.assertAlmostEqual(
                row["turnover_total"], float(turnover.sum()), places=12
            )
            self.assertAlmostEqual(
                row["total_return_strategy"],
                float(np.expm1(net.sum())),
                places=11,
            )
            self.assertAlmostEqual(
                row["total_return_buyhold"],
                float(np.expm1(actual.sum())),
                places=11,
            )
            expected_relative = (
                (1.0 + float(np.expm1(net.sum())))
                / (1.0 + float(np.expm1(actual.sum())))
                - 1.0
            )
            self.assertAlmostEqual(
                row["relative_return"], expected_relative, places=11
            )
            self.assertAlmostEqual(
                row["long_share"], float(np.mean(position > 0)), places=12
            )
            self.assertAlmostEqual(
                row["short_share"], float(np.mean(position < 0)), places=12
            )
            self.assertAlmostEqual(
                row["flat_share"], float(np.mean(position == 0)), places=12
            )
            mask = position != 0
            self.assertAlmostEqual(
                row["hit_rate"],
                float((np.sign(actual[mask]) == position[mask]).mean()),
                places=12,
            )

        # Первый шаг теста не должен теряться из-за лишнего сдвига позиции.
        sample_key = ("car", "Volkswagen", "ARIMA", "recursive")
        group, position, previous, turnover, actual, net = self._strategy(sample_key)
        self.assertNotEqual(position[0], 0.0)
        self.assertEqual(previous[0], 0.0)
        self.assertEqual(turnover[0], abs(position[0]))
        self.assertAlmostEqual(
            net[0], position[0] * actual[0] - TX_COST * abs(position[0]), places=12
        )

    def test_financial_risk_formulas(self):
        z95 = stats.norm.ppf(0.95)
        z99 = stats.norm.ppf(0.99)
        for _, row in self.metrics.iterrows():
            key = (
                row["dataset"],
                row["ticker"],
                row["model"],
                row["protocol"],
            )
            group, position, _, _, actual, net = self._strategy(key)
            predicted = group["predicted"].to_numpy(float)
            n = len(net)
            total, annual = (
                float(np.expm1(net.sum())),
                float((1.0 + float(np.expm1(net.sum()))) ** (TRADING_DAYS / n) - 1.0),
            )
            self.assertAlmostEqual(row["ann_return"], annual, places=11)
            _, ann_buyhold = (
                float(np.expm1(actual.sum())),
                float((1.0 + float(np.expm1(actual.sum()))) ** (TRADING_DAYS / n) - 1.0),
            )
            self.assertAlmostEqual(row["ann_return_buyhold"], ann_buyhold, places=11)

            daily_vol = float(np.std(net, ddof=1))
            self.assertAlmostEqual(
                row["volatility_ann"], daily_vol * np.sqrt(TRADING_DAYS), places=11
            )
            beta = float(
                np.cov(net, actual, ddof=1)[0, 1]
                / np.var(actual, ddof=1)
            )
            self.assertAlmostEqual(row["beta_vs_asset"], beta, places=11)
            sharpe = (
                (np.mean(net) - RF_ANNUAL / TRADING_DAYS)
                / daily_vol
                * np.sqrt(TRADING_DAYS)
            )
            self.assertAlmostEqual(row["sharpe"], float(sharpe), places=11)
            excess = net - RF_ANNUAL / TRADING_DAYS
            downside_deviation = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
            sortino = np.mean(excess) / downside_deviation * np.sqrt(TRADING_DAYS)
            self.assertAlmostEqual(row["sortino"], float(sortino), places=11)
            wealth = np.concatenate(([1.0], np.exp(np.cumsum(net))))
            max_drawdown = float(
                np.min(wealth / np.maximum.accumulate(wealth) - 1.0)
            )
            self.assertAlmostEqual(
                row["calmar"], annual / abs(max_drawdown), places=11
            )

            var95 = float(-np.quantile(net, 0.05))
            var99 = float(-np.quantile(net, 0.01))
            cvar95 = float(-net[net <= np.quantile(net, 0.05)].mean())
            var95_param = float(-(np.mean(net) - z95 * daily_vol))
            sigma_residual = float(np.std(actual - predicted, ddof=1))
            var95_forecast = float(-(np.mean(net) - z95 * sigma_residual))
            self.assertAlmostEqual(row["VaR95_hist"], var95, places=11)
            self.assertAlmostEqual(row["VaR99_hist"], var99, places=11)
            self.assertAlmostEqual(row["VaR95_param"], var95_param, places=11)
            self.assertAlmostEqual(row["CVaR95_hist"], cvar95, places=11)
            self.assertAlmostEqual(
                row["sigma_residual"], sigma_residual, places=11
            )
            self.assertAlmostEqual(
                row["VaR95_forecast"], var95_forecast, places=11
            )
            rho = cvar95 / daily_vol
            raroi = annual / (cvar95 * np.sqrt(TRADING_DAYS))
            el_period = max(0.0, -float(np.mean(net)) * n)
            ec = z99 * daily_vol * np.sqrt(n)
            raroc = total / ec
            self.assertAlmostEqual(row["rho_risk"], rho, places=11)
            self.assertAlmostEqual(row["RAROI"], raroi, places=11)
            self.assertAlmostEqual(row["EL_period"], el_period, places=11)
            self.assertAlmostEqual(row["EC_capital_99"], ec, places=11)
            self.assertAlmostEqual(row["RAROC"], raroc, places=11)

    def test_summaries_and_rank_comparison(self):
        self.assertEqual(len(self.summary), 30)
        self.assertEqual(
            self.summary.duplicated(["dataset", "protocol", "model"]).sum(), 0
        )
        merged = self.summary.merge(
            self.metrics.groupby(
                ["dataset", "protocol", "model"], as_index=False
            ).agg(
                expected_mean_relative_return=("relative_return", "mean"),
                expected_mean_RAROI=("RAROI", "mean"),
                expected_mean_RAROC=("RAROC", "mean"),
                expected_mean_volatility_ann=("volatility_ann", "mean"),
                expected_mean_VaR95_hist=("VaR95_hist", "mean"),
            ),
            on=["dataset", "protocol", "model"],
            how="left",
            validate="one_to_one",
        )
        self.assertEqual(len(merged), len(self.summary))
        for column in [
            "mean_relative_return",
            "mean_RAROI",
            "mean_RAROC",
            "mean_volatility_ann",
            "mean_VaR95_hist",
        ]:
            np.testing.assert_allclose(
                merged[column],
                merged[f"expected_{column}"],
                rtol=1e-11,
                atol=1e-12,
            )

        self.assertEqual(len(self.ranks), 90)
        keys = ["dataset", "ticker", "protocol", "model"]
        self.assertEqual(self.ranks.duplicated(keys).sum(), 0)
        merged_ranks = self.ranks.merge(
            self.metrics[keys + ["relative_return", "sharpe", "RAROI", "RAROC", "EC_capital_99"]],
            on=keys,
            suffixes=("", "_metrics"),
            validate="one_to_one",
        )
        self.assertEqual(len(merged_ranks), 90)
        for column in ["relative_return", "sharpe", "RAROI", "RAROC", "EC_capital_99"]:
            np.testing.assert_allclose(
                merged_ranks[column],
                merged_ranks[f"{column}_metrics"],
                rtol=1e-12,
                atol=1e-15,
            )
        np.testing.assert_allclose(
            self.ranks["rank_diff"],
            self.ranks["rank_RAROC"] - self.ranks["rank_RAROI"],
            rtol=0.0,
            atol=1e-12,
        )
        for _, group in self.ranks.groupby(["dataset", "ticker", "protocol"]):
            expected_raroi = group["RAROI"].rank(ascending=False, method="min")
            expected_raroc = group["RAROC"].rank(ascending=False, method="min")
            np.testing.assert_allclose(group["rank_RAROI"], expected_raroi)
            np.testing.assert_allclose(group["rank_RAROC"], expected_raroc)

    def test_charts_and_notebook_execution(self):
        existing = {path.name for path in CHARTS_DIR.glob("*.png")}
        self.assertEqual(existing, EXPECTED_CHARTS)
        for name in EXPECTED_CHARTS:
            path = CHARTS_DIR / name
            self.assertGreater(path.stat().st_size, 1000)

        nb = json.loads(
            (REPO_ROOT / "risk_return_analysis.ipynb").read_text(encoding="utf-8")
        )
        code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(nb["cells"]), 19)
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
