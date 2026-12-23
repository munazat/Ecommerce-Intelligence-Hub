"""Tests for weekly forecasting and rolling-origin backtesting.

A synthetic weekly series with a known annual cycle, a Christmas closure and noise stands in
for the warehouse. The backtest tests pin the property that matters most: no forecast ever sees
the weeks it is scored on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hub.models import forecasting as fc
from hub.models.forecast_report import choose_model


def weekly_series(weeks: int = 110, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2009-12-06", periods=weeks, freq="W-SUN")
    angle = 2 * np.pi * index.dayofyear.to_numpy() / 365.25
    values = 150_000 * np.exp(0.35 * np.sin(angle - 1.8) + rng.normal(0, 0.06, weeks))
    closure = fc.christmas_closure(index).astype(bool)
    values[closure] = values[closure] * 0.1
    return pd.Series(values, index=index, name="revenue")


def test_weekly_revenue_drops_a_trailing_partial_week() -> None:
    orders = pd.DataFrame(
        {
            "invoice_date": pd.to_datetime(
                ["2011-11-28 10:00", "2011-12-02 10:00", "2011-12-07 09:00"]
            ),
            "net_revenue": [100.0, 50.0, 30.0],
        }
    )
    series = fc.weekly_revenue(orders)

    # Data ends Wednesday 7 December, so the week ending Sunday 11 December is incomplete.
    assert series.index[-1] == pd.Timestamp("2011-12-04")
    assert series.iloc[-1] == 150.0


def test_christmas_closure_flags_only_the_holiday_weeks() -> None:
    index = pd.date_range("2010-12-12", periods=5, freq="W-SUN")
    assert fc.christmas_closure(index).tolist() == [0.0, 0.0, 1.0, 1.0, 0.0]


def test_closure_adjustment_interpolates_and_learns_the_factor() -> None:
    series = weekly_series()
    adjusted, factor = fc.closure_adjusted(series)
    closure = fc.christmas_closure(series.index).astype(bool)

    assert factor == pytest.approx(0.1, rel=0.25)
    assert (adjusted[~closure] == series[~closure]).all()
    assert (adjusted[closure] > series[closure]).all()


@pytest.mark.parametrize("model", fc.MODELS)
def test_every_model_returns_ordered_positive_intervals(model: str) -> None:
    result = fc.forecast(weekly_series(), model, horizon=13)
    frame = result.frame

    assert len(frame) == 13
    assert (frame >= 0).all().all()
    assert (frame["lo95"] <= frame["lo80"] + 1e-6).all()
    assert (frame["lo80"] <= frame["mean"] + 1e-6).all()
    assert (frame["mean"] <= frame["hi80"] + 1e-6).all()
    assert (frame["hi80"] <= frame["hi95"] + 1e-6).all()
    assert frame.index[0] == weekly_series().index[-1] + pd.Timedelta(weeks=1)


def test_quarter_total_interval_comes_from_simulated_paths() -> None:
    result = fc.forecast(weekly_series(), "seasonal_naive")
    median, low, high = result.total_interval(0.80)

    assert low < median < high
    assert median == pytest.approx(result.frame["mean"].sum(), rel=0.15)


def test_seasonal_naive_repeats_last_year() -> None:
    series = weekly_series()
    result = fc.seasonal_naive(series, horizon=4)
    expected = series.iloc[-fc.SEASON : -fc.SEASON + 4].to_numpy()

    assert result.frame["mean"].to_numpy() == pytest.approx(expected, rel=1e-9)


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        fc.forecast(weekly_series(), "prophet")


def test_metrics_on_hand_computable_values() -> None:
    history = np.array([1.0] * 52 + [2.0] * 52)
    assert fc.mase(np.array([3.0]), np.array([2.0]), history) == pytest.approx(1.0)
    assert fc.smape(np.array([100.0]), np.array([100.0])) == 0.0
    assert fc.smape(np.array([0.0]), np.array([0.0])) == 0.0
    assert fc.smape(np.array([100.0]), np.array([0.0])) == pytest.approx(2.0)


def test_backtest_never_trains_on_the_weeks_it_scores() -> None:
    series = weekly_series()
    folds, rows = fc.backtest(series, models=("seasonal_naive",), step=6)

    for fold in folds.itertuples():
        scored = rows.loc[rows["fold"] == fold.fold, "week"]
        assert scored.min() > fold.origin
    assert folds["fold"].nunique() == len(fc.rolling_origins(len(series), step=6))


def test_scoreboard_reports_the_margin_over_the_baseline() -> None:
    folds, _ = fc.backtest(weekly_series(), models=("seasonal_naive", "ets"), step=8)
    board = fc.scoreboard(folds).set_index("model")

    assert board.loc["seasonal_naive", "mase_vs_naive_pct"] == pytest.approx(0.0)
    assert set(board.columns) >= {"mase", "smape", "coverage_80", "coverage_95", "folds"}


def test_selection_rule_refuses_a_model_with_untrustworthy_intervals() -> None:
    board = pd.DataFrame(
        {
            "model": ["ets", "seasonal_naive"],
            "label": ["ETS", "Seasonal naive"],
            "mase": [0.9, 1.0],
            "coverage_80": [0.5, 0.75],
        }
    )
    chosen, reason = choose_model(board)
    assert chosen == "seasonal_naive"
    assert "baseline" in reason

    board.loc[0, "coverage_80"] = 0.8
    chosen, reason = choose_model(board)
    assert chosen == "ets"
    assert "10.0% below" in reason


def test_rolling_origins_reject_a_series_too_short_to_backtest() -> None:
    with pytest.raises(ValueError, match="too short"):
        fc.rolling_origins(40)
