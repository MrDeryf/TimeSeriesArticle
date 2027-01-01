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
VAR_WINDOW = 60
VAR_MIN_PERIODS = 20

EXPECTED_TEST_SIZES = {
    "Volkswagen": 601,
    "Renault": 606,
    "Li Auto": 234,
    "NIO": 305,
    "Nike": 595,
    "Puma": 601,
}

EXPECTED_MODELS = {
    "ARIMA", "SARIMA_5", "SARIMA_21", "MLP",
    "LightGBM", "LSTM", "GRU", "Chronos-3",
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

PREDICTION_FILES = [
    "arima_predictions_all.csv",
    "mlp_predictions_all.csv",
    "lightgbm_predictions_all.csv",
    "recurrent_predictions_all.csv",
    "chronos3_predictions_all.csv",
]
KEY_COLUMNS = ["dataset", "ticker", "model", "protocol"]


def rolling_parametric_var(returns, level):
    values = np.asarray(returns, dtype=float)
    out = np.full(len(values), np.nan)
    z = stats.norm.ppf(level)
    for t in range(len(values)):
        past = values[max(0, t - VAR_WINDOW):t]
        if len(past) >= VAR_MIN_PERIODS:
            out[t] = -(past.mean() - z * past.std(ddof=1))
    return out


def kupiec(breaches, level):
    breaches = np.asarray(breaches, dtype=int)
    n = len(breaches)
    x = int(breaches.sum())
    p = 1.0 - level
    null_ll = (n - x) * np.log1p(-p) + x * np.log(p)
    p_hat = x / n
    if x == 0:
        alt_ll = n * np.log1p(-p_hat)
    elif x == n:
        alt_ll = n * np.log(p_hat)
    else:
        alt_ll = (n - x) * np.log1p(-p_hat) + x * np.log(p_hat)
    lr = max(0.0, 2.0 * (alt_ll - null_ll))
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen_independence(breaches):
    states = np.asarray(breaches, dtype=int)
    if len(states) < 2:
        return np.nan, np.nan
    previous, current = states[:-1], states[1:]
    n00 = int(((previous == 0) & (current == 0)).sum())
    n01 = int(((previous == 0) & (current == 1)).sum())
    n10 = int(((previous == 1) & (current == 0)).sum())
    n11 = int(((previous == 1) & (current == 1)).sum())

    def log_like(k, n, p):
        if n == 0:
            return 0.0
        if p <= 0:
            return 0.0 if k == 0 else -np.inf
        if p >= 1:
            return 0.0 if k == n else -np.inf
        return k * np.log(p) + (n - k) * np.log1p(-p)

    p01 = n01 / (n00 + n01) if n00 + n01 else np.nan
    p11 = n11 / (n10 + n11) if n10 + n11 else np.nan
    p_unconditional = (n01 + n11) / (len(states) - 1)
    markov = log_like(n01, n00 + n01, p01) + log_like(n11, n10 + n11, p11)
    independent = log_like(n01 + n11, len(states) - 1, p_unconditional)
    lr = max(0.0, 2.0 * (markov - independent))
    return lr, float(stats.chi2.sf(lr, 1))


class Stage5RiskOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = pd.read_csv(RESULTS_DIR / "risk_adjusted_metrics_all.csv")
        cls.summary = pd.read_csv(RESULTS_DIR / "risk_model_summary.csv")
        cls.ranks = pd.read_csv(RESULTS_DIR / "risk_rank_comparison.csv")
        cls.diagnostics = pd.read_csv(RESULTS_DIR / "var_backtest_diagnostics.csv")
        cls.var_paths = pd.read_csv(
            RESULTS_DIR / "var_forecast_paths.csv", parse_dates=["Date"]
        )
        cls.sensitivity = pd.read_csv(RESULTS_DIR / "risk_cost_sensitivity.csv")
        cls.var_window_sensitivity = pd.read_csv(
            RESULTS_DIR / "var_window_sensitivity.csv"
        )
        cls.predictions = pd.concat(
            [
                pd.read_csv(RESULTS_DIR / name, parse_dates=["Date"])
                for name in PREDICTION_FILES
            ],
            ignore_index=True,
        )
        cls._strategy_cache = {}

    @staticmethod
    def _build_group(group):
        group = group.sort_values("Date").copy()
        position = np.sign(group["predicted"].to_numpy(float))
        previous = np.concatenate(([0.0], position[:-1]))
        turnover = np.abs(position - previous)
        actual_log = group["actual"].to_numpy(float)
        asset_simple = np.expm1(actual_log)
        transaction_costs = TX_COST * turnover
        net = position * asset_simple - transaction_costs
        return group, position, previous, turnover, actual_log, asset_simple, net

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
        self.assertEqual(len(self.diagnostics), 90)
        self.assertEqual(len(self.summary), 30)
        self.assertEqual(len(self.ranks), 90)
        self.assertEqual(len(self.sensitivity), 540)
        self.assertEqual(len(self.var_paths), len(self.predictions))
        self.assertFalse(self.metrics.duplicated(KEY_COLUMNS).any())
        self.assertFalse(self.diagnostics.duplicated(KEY_COLUMNS).any())
        self.assertFalse(
            self.sensitivity.duplicated(KEY_COLUMNS + ["scenario"]).any()
        )
        self.assertEqual(
            self.metrics["protocol"].value_counts().to_dict(),
            {"recursive": 42, "walk_forward": 42, "zero_shot": 6},
        )
        self.assertEqual(set(self.metrics["model"]), EXPECTED_MODELS)
        self.assertEqual(
            self.metrics["model"].value_counts().to_dict(),
            {
                "ARIMA": 12, "SARIMA_5": 12, "SARIMA_21": 12, "MLP": 12,
                "LightGBM": 12, "LSTM": 12, "GRU": 12, "Chronos-3": 6,
            },
        )
        self.assertEqual(
            self.metrics.set_index("ticker")["days"].groupby(level=0).first().to_dict(),
            EXPECTED_TEST_SIZES,
        )
        required = [
            "total_return_strategy", "total_return_buyhold", "relative_return",
            "ann_return", "ann_return_buyhold", "max_drawdown",
            "volatility_ann", "beta_vs_asset", "sharpe", "sortino", "calmar",
            "hit_rate", "long_share", "short_share", "flat_share",
            "turnover_total", "commission_costs", "slippage_costs",
            "transaction_costs", "borrow_costs", "op_costs",
            "VaR95_hist", "VaR99_hist", "VaR95_param", "VaR99_param",
            "CVaR95_hist", "CVaR99_hist", "sigma_residual",
            "sigma_residual_rolling_mean", "VaR95_forecast", "VaR99_forecast",
            "VaR95_forecast_days", "VaR99_forecast_days",
            "VaR95_breaches", "VaR99_breaches",
            "VaR95_breach_rate", "VaR99_breach_rate",
            "rho_risk", "RAROI", "EL_period", "EC_capital_99", "RAROC",
            "risk_schema_version",
        ]
        for column in required:
            self.assertIn(column, self.metrics.columns)
        numeric = self.metrics.select_dtypes(include=[np.number])
        self.assertTrue(np.isfinite(numeric.to_numpy(float)).all())
        self.assertTrue(
            (self.metrics["risk_schema_version"] == "simple_returns_rolling_var_v2").all()
        )
        np.testing.assert_allclose(
            self.metrics["long_share"] + self.metrics["short_share"] + self.metrics["flat_share"],
            1.0, atol=1e-12,
        )
        np.testing.assert_allclose(
            self.metrics["transaction_costs"],
            TX_COST * self.metrics["turnover_total"],
            rtol=1e-12, atol=1e-15,
        )
        np.testing.assert_allclose(
            self.metrics["op_costs"],
            self.metrics["transaction_costs"] + self.metrics["borrow_costs"],
            rtol=1e-12, atol=1e-15,
        )

    def test_simple_return_strategy_timing_and_costs(self):
        for _, row in self.metrics.iterrows():
            key = tuple(row[c] for c in KEY_COLUMNS)
            group, position, previous, turnover, actual_log, asset, net = self._strategy(key)
            self.assertTrue((position != 0).all())
            self.assertEqual(len(net), row["days"])
            self.assertAlmostEqual(row["turnover_total"], turnover.sum(), places=10)
            self.assertAlmostEqual(
                row["total_return_strategy"], np.prod(1.0 + net) - 1.0, places=10
            )
            self.assertAlmostEqual(
                row["total_return_buyhold"], np.prod(1.0 + asset) - 1.0, places=10
            )
            expected_relative = (
                (1.0 + np.prod(1.0 + net) - 1.0)
                / (1.0 + np.prod(1.0 + asset) - 1.0)
                - 1.0
            )
            self.assertAlmostEqual(row["relative_return"], expected_relative, places=10)
            self.assertAlmostEqual(row["long_share"], np.mean(position > 0), places=12)
            self.assertAlmostEqual(row["short_share"], np.mean(position < 0), places=12)
            self.assertAlmostEqual(row["flat_share"], np.mean(position == 0), places=12)
            mask = position != 0
            self.assertAlmostEqual(
                row["hit_rate"],
                np.mean(np.sign(actual_log[mask]) == position[mask]),
                places=12,
            )

        sample_key = ("car", "Volkswagen", "ARIMA", "recursive")
        _, position, previous, turnover, _, asset, net = self._strategy(sample_key)
        self.assertNotEqual(position[0], 0.0)
        self.assertEqual(previous[0], 0.0)
        self.assertEqual(turnover[0], abs(position[0]))
        self.assertAlmostEqual(
            net[0], position[0] * asset[0] - TX_COST * abs(position[0]), places=12
        )
        # Long -> Short and Short -> Long turnover is exactly 2.
        synthetic_position = np.array([1.0, -1.0, 1.0, 0.0])
        synthetic_previous = np.r_[0.0, synthetic_position[:-1]]
        synthetic_turnover = np.abs(synthetic_position - synthetic_previous)
        np.testing.assert_array_equal(synthetic_turnover, [1.0, 2.0, 2.0, 1.0])

    def test_simple_compounding_risk_formulas(self):
        z95 = stats.norm.ppf(0.95)
        z99 = stats.norm.ppf(0.99)
        for _, row in self.metrics.iterrows():
            key = tuple(row[c] for c in KEY_COLUMNS)
            _, _, _, _, actual_log, asset, net = self._strategy(key)
            n = len(net)
            wealth = float(np.prod(1.0 + net))
            total = wealth - 1.0
            annual = wealth ** (TRADING_DAYS / n) - 1.0
            bh_wealth = float(np.prod(1.0 + asset))
            bh_total = bh_wealth - 1.0
            bh_annual = bh_wealth ** (TRADING_DAYS / n) - 1.0

            self.assertAlmostEqual(row["total_return_strategy"], total, places=10)
            self.assertAlmostEqual(row["ann_return"], annual, places=10)
            self.assertAlmostEqual(row["total_return_buyhold"], bh_total, places=10)
            self.assertAlmostEqual(row["ann_return_buyhold"], bh_annual, places=10)

            daily_vol = float(np.std(net, ddof=1))
            self.assertAlmostEqual(
                row["volatility_ann"], daily_vol * np.sqrt(TRADING_DAYS), places=10
            )
            beta = np.cov(net, asset, ddof=1)[0, 1] / np.var(asset, ddof=1)
            self.assertAlmostEqual(row["beta_vs_asset"], beta, places=10)
            sharpe = np.mean(net) / daily_vol * np.sqrt(TRADING_DAYS)
            self.assertAlmostEqual(row["sharpe"], sharpe, places=10)
            downside = np.sqrt(np.mean(np.minimum(net, 0.0) ** 2))
            sortino = np.mean(net) / downside * np.sqrt(TRADING_DAYS)
            self.assertAlmostEqual(row["sortino"], sortino, places=10)

            curve = np.r_[1.0, np.cumprod(1.0 + net)]
            drawdown = curve / np.maximum.accumulate(curve) - 1.0
            max_dd = abs(float(np.min(drawdown)))
            self.assertAlmostEqual(row["max_drawdown"], max_dd, places=10)
            self.assertAlmostEqual(row["calmar"], annual / max_dd, places=10)

            var95 = -np.quantile(net, 0.05)
            var99 = -np.quantile(net, 0.01)
            cvar95 = -net[net <= np.quantile(net, 0.05)].mean()
            cvar99 = -net[net <= np.quantile(net, 0.01)].mean()
            var95_param = -(np.mean(net) - z95 * daily_vol)
            self.assertAlmostEqual(row["VaR95_hist"], var95, places=10)
            self.assertAlmostEqual(row["VaR99_hist"], var99, places=10)
            self.assertAlmostEqual(row["CVaR95_hist"], cvar95, places=10)
            self.assertAlmostEqual(row["CVaR99_hist"], cvar99, places=10)
            self.assertAlmostEqual(row["VaR95_param"], var95_param, places=10)

            residuals = actual_log - self.predictions[
                (self.predictions["dataset"] == row["dataset"])
                & (self.predictions["ticker"] == row["ticker"])
                & (self.predictions["model"] == row["model"])
                & (self.predictions["protocol"] == row["protocol"])
            ].sort_values("Date")["predicted"].to_numpy(float)
            self.assertAlmostEqual(
                row["sigma_residual"], np.std(residuals, ddof=1), places=10
            )
            rho = cvar95 / daily_vol
            raroi = annual / (cvar95 * np.sqrt(TRADING_DAYS))
            el = max(0.0, -np.mean(net) * n)
            ec = z99 * daily_vol * np.sqrt(n)
            raroc = total / ec
            self.assertAlmostEqual(row["rho_risk"], rho, places=10)
            self.assertAlmostEqual(row["RAROI"], raroi, places=10)
            self.assertAlmostEqual(row["EL_period"], el, places=10)
            self.assertAlmostEqual(row["EC_capital_99"], ec, places=10)
            self.assertAlmostEqual(row["RAROC"], raroc, places=10)

    def test_rolling_var_paths_backtests_and_no_future_information(self):
        for _, row in self.metrics.iterrows():
            key = tuple(row[c] for c in KEY_COLUMNS)
            _, _, _, _, _, _, net = self._strategy(key)
            path = self.var_paths[
                (self.var_paths["dataset"] == row["dataset"])
                & (self.var_paths["ticker"] == row["ticker"])
                & (self.var_paths["model"] == row["model"])
                & (self.var_paths["protocol"] == row["protocol"])
            ].sort_values("Date")
            self.assertEqual(len(path), len(net))

            for level, suffix in [(0.95, "95"), (0.99, "99")]:
                expected = rolling_parametric_var(net, level)
                actual = path[f"VaR{suffix}_forecast"].to_numpy(float)
                np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
                valid = np.isfinite(expected)
                breaches = (net[valid] < -expected[valid]).astype(int)
                self.assertEqual(int(valid.sum()), row[f"VaR{suffix}_forecast_days"])
                self.assertEqual(int(breaches.sum()), row[f"VaR{suffix}_breaches"])
                self.assertAlmostEqual(
                    row[f"VaR{suffix}_breach_rate"], breaches.mean(), places=12
                )
                self.assertAlmostEqual(
                    row[f"VaR{suffix}_forecast"], np.nanmean(expected), places=10
                )

                diag = self.diagnostics[
                    (self.diagnostics["dataset"] == row["dataset"])
                    & (self.diagnostics["ticker"] == row["ticker"])
                    & (self.diagnostics["model"] == row["model"])
                    & (self.diagnostics["protocol"] == row["protocol"])
                ].iloc[0]
                kupiec_lr, kupiec_p = kupiec(breaches, level)
                ind_lr, ind_p = christoffersen_independence(breaches)
                self.assertAlmostEqual(diag[f"kupiec_lr{suffix}"], kupiec_lr, places=8)
                self.assertAlmostEqual(diag[f"kupiec_pvalue{suffix}"], kupiec_p, places=8)
                self.assertAlmostEqual(
                    diag[f"christoffersen_ind_lr{suffix}"], ind_lr, places=8
                )
                self.assertAlmostEqual(
                    diag[f"christoffersen_ind_pvalue{suffix}"], ind_p, places=8
                )
                cc_lr = kupiec_lr + ind_lr
                cc_p = stats.chi2.sf(cc_lr, 2)
                self.assertAlmostEqual(
                    diag[f"conditional_coverage_lr{suffix}"], cc_lr, places=8
                )
                self.assertAlmostEqual(
                    diag[f"conditional_coverage_pvalue{suffix}"], cc_p, places=8
                )

        # Future-return mutation must not change earlier rolling VaR values.
        rng = np.random.default_rng(7)
        series = rng.normal(0.0, 0.02, size=300)
        before = rolling_parametric_var(series, 0.95)
        mutated = series.copy()
        mutated[120:] += rng.normal(0.0, 0.05, size=180)
        after = rolling_parametric_var(mutated, 0.95)
        np.testing.assert_allclose(before[:121], after[:121], equal_nan=True)

    def test_summaries_ranks_and_cost_sensitivity(self):
        self.assertEqual(len(self.summary), 30)
        self.assertFalse(
            self.summary.duplicated(["dataset", "protocol", "model"]).any()
        )
        merged = self.summary.merge(
            self.metrics.groupby(["dataset", "protocol", "model"], as_index=False).agg(
                expected_relative=("relative_return", "mean"),
                expected_raroi=("RAROI", "mean"),
                expected_raroc=("RAROC", "mean"),
                expected_maxdd=("max_drawdown", "mean"),
                expected_var95=("VaR95_forecast", "mean"),
            ),
            on=["dataset", "protocol", "model"],
            validate="one_to_one",
        )
        for saved, expected in [
            ("mean_relative_return", "expected_relative"),
            ("mean_RAROI", "expected_raroi"),
            ("mean_RAROC", "expected_raroc"),
            ("mean_max_drawdown", "expected_maxdd"),
            ("mean_VaR95_forecast", "expected_var95"),
        ]:
            np.testing.assert_allclose(
                merged[saved], merged[expected], rtol=1e-11, atol=1e-13
            )

        self.assertEqual(len(self.ranks), 90)
        for _, group in self.ranks.groupby(["dataset", "ticker", "protocol"]):
            np.testing.assert_allclose(
                group["rank_RAROI"], group["RAROI"].rank(ascending=False, method="min")
            )
            np.testing.assert_allclose(
                group["rank_RAROC"], group["RAROC"].rank(ascending=False, method="min")
            )

        base = self.sensitivity[self.sensitivity["scenario"] == "base_0.10pct_one_way"]
        self.assertEqual(len(base), 90)
        base_check = self.metrics.merge(
            base, on=KEY_COLUMNS, suffixes=("", "_sensitivity"), validate="one_to_one"
        )
        for column in [
            "total_return_strategy", "ann_return", "relative_return",
            "max_drawdown", "RAROI", "RAROC", "op_costs",
        ]:
            np.testing.assert_allclose(
                base_check[column],
                base_check[f"{column}_sensitivity"],
                rtol=1e-10,
                atol=1e-12,
            )
        scenario_mean = self.sensitivity.groupby("scenario")["total_return_strategy"].mean()
        self.assertLess(
            scenario_mean["commission_0.20pct_one_way"],
            scenario_mean["base_0.10pct_one_way"],
        )
        self.assertLess(
            scenario_mean["short_borrow_5pct_annual"],
            scenario_mean["short_borrow_1pct_annual"],
        )

    def test_var_window_sensitivity_appendix(self):
        sensitivity = self.var_window_sensitivity
        self.assertEqual(len(sensitivity), 540)
        self.assertEqual(
            sensitivity["var_window"].value_counts().to_dict(),
            {20: 180, 60: 180, 120: 180},
        )
        self.assertEqual(set(sensitivity["level"]), {95, 99})
        self.assertFalse(
            sensitivity.duplicated(
                KEY_COLUMNS + ["var_window", "level"]
            ).any()
        )
        self.assertTrue(sensitivity["breach_rate"].between(0.0, 1.0).all())
        self.assertTrue((sensitivity["forecast_days"] > 0).all())
        self.assertTrue(sensitivity["mean_forecast_var"].notna().all())
        self.assertTrue(sensitivity["kupiec_pvalue"].between(0.0, 1.0).all())

    def test_charts_and_notebook_execution(self):
        existing = {path.name for path in CHARTS_DIR.glob("*.png")}
        self.assertEqual(existing, EXPECTED_CHARTS)
        for name in EXPECTED_CHARTS:
            self.assertGreater((CHARTS_DIR / name).stat().st_size, 1000)

        nb = json.loads((REPO_ROOT / "risk_return_analysis.ipynb").read_text(encoding="utf-8"))
        code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(nb["cells"]), 22)
        self.assertEqual(len(code_cells), 14)
        self.assertEqual(
            [cell.get("execution_count") for cell in code_cells],
            list(range(1, len(code_cells) + 1)),
        )
        for index, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            compile("".join(cell["source"]), f"cell {index}", "exec")
            self.assertFalse(
                any(o.get("output_type") == "error" for o in cell.get("outputs", []))
            )
            self.assertFalse(
                any(
                    o.get("output_type") == "stream" and o.get("name") == "stderr"
                    for o in cell.get("outputs", [])
                )
            )


if __name__ == "__main__":
    unittest.main()
