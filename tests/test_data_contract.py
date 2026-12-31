from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_series_equal

REPO_ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "car": {
        "path": REPO_ROOT / "Data" / "car_data_preprocessed.csv",
        "prices": ["Volkswagen", "Renault", "Li Auto", "NIO"],
    },
    "sneakers": {
        "path": REPO_ROOT / "Data" / "sneakers_data_preprocessed.csv",
        "prices": ["Nike", "Puma"],
    },
}

LAGS = 10
ROLLING_WINDOWS = [5, 10, 20, 50]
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


class DataContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = {}
        for name, cfg in DATASETS.items():
            cls.frames[name] = pd.read_csv(
                cfg["path"], parse_dates=["Date"], index_col="Date"
            )

    def test_expected_columns_and_no_group_mixing(self):
        for name, cfg in DATASETS.items():
            df = self.frames[name]
            prices = cfg["prices"]
            self.assertEqual(list(df.columns[: len(prices)]), prices)

            other_prices = set()
            for other, other_cfg in DATASETS.items():
                if other != name:
                    other_prices.update(other_cfg["prices"])
            for other_price in other_prices:
                self.assertNotIn(other_price, df.columns)

            expected = list(prices)
            expected += [f"{price}_target" for price in prices]
            for price in prices:
                target = f"{price}_target"
                expected += [f"{target}_lag{lag}" for lag in range(1, LAGS + 1)]
                for window in ROLLING_WINDOWS:
                    expected += [
                        f"{target}_rolling_{stat}_{window}"
                        for stat in ("mean", "std", "min", "max")
                    ]
            expected += CALENDAR_COLS
            self.assertEqual(list(df.columns), expected)

    def test_index_contract(self):
        for name, cfg in DATASETS.items():
            df = self.frames[name]
            self.assertTrue(df.index.is_monotonic_increasing, name)
            self.assertTrue(df.index.is_unique, name)
            self.assertFalse((df.index.day_of_week >= 5).any(), name)
            self.assertFalse(df.isna().all(axis=1).any(), name)

    def test_targets_are_log_returns_on_valid_observations(self):
        for name, cfg in DATASETS.items():
            df = self.frames[name]
            for price_col in cfg["prices"]:
                valid_prices = df[price_col].dropna()
                expected = np.log(valid_prices).diff().reindex(df.index)
                assert_series_equal(
                    df[f"{price_col}_target"],
                    expected,
                    check_names=False,
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_features_use_only_past_valid_observations(self):
        for name, cfg in DATASETS.items():
            df = self.frames[name]
            for price_col in cfg["prices"]:
                target_col = f"{price_col}_target"
                valid_targets = df[target_col].dropna()

                for lag in range(1, LAGS + 1):
                    expected = valid_targets.shift(lag).reindex(df.index)
                    assert_series_equal(
                        df[f"{target_col}_lag{lag}"],
                        expected,
                        check_names=False,
                        rtol=1e-12,
                        atol=1e-12,
                    )

                shifted = valid_targets.shift(1)
                for window in ROLLING_WINDOWS:
                    checks = {
                        "mean": shifted.rolling(window).mean(),
                        "std": shifted.rolling(window, min_periods=window).std(ddof=1),
                        "min": shifted.rolling(window).min(),
                        "max": shifted.rolling(window).max(),
                    }
                    for stat, expected in checks.items():
                        assert_series_equal(
                            df[f"{target_col}_rolling_{stat}_{window}"],
                            expected.reindex(df.index),
                            check_names=False,
                            rtol=1e-12,
                            atol=1e-12,
                        )

    def test_calendar_features(self):
        for name, cfg in DATASETS.items():
            df = self.frames[name]
            idx = df.index
            expected = {
                "day_of_week": idx.day_of_week,
                "day_of_month": idx.day,
                "month": idx.month,
                "quarter": idx.quarter,
                "day_of_year": idx.day_of_year,
                "week_of_year": idx.isocalendar().week.astype(int),
                "is_month_start": idx.is_month_start.astype(int),
                "is_month_end": idx.is_month_end.astype(int),
                "is_quarter_start": idx.is_quarter_start.astype(int),
                "is_quarter_end": idx.is_quarter_end.astype(int),
                "is_year_start": idx.is_year_start.astype(int),
                "is_year_end": idx.is_year_end.astype(int),
                "is_friday": (idx.day_of_week == 4).astype(int),
                "is_monday": (idx.day_of_week == 0).astype(int),
            }
            for col, values in expected.items():
                np.testing.assert_array_equal(df[col].to_numpy(), np.asarray(values))


if __name__ == "__main__":
    unittest.main()
