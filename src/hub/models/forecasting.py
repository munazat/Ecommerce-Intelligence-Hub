"""Weekly revenue forecasting with honest, backtested uncertainty.

Business question 3: *what will total revenue look like next quarter, with uncertainty bands?*

Why weekly: daily revenue in this business is dominated by the trading calendar (Saturday is
closed, Thursday runs at 1.44x the average day -- see ``docs/key_findings.md``), so a daily
model spends its capacity on the week shape. Weekly sums absorb that and leave the signal the
stakeholder plans against: trend, Q4 ramp and the Christmas closure.

The candidates, deliberately few and deliberately different:

* **Seasonal naive** -- same week last year. The baseline. With two years of history it is
  genuinely hard to beat, and the write-up says so if nothing does.
* **ETS** -- damped additive trend on log revenue, no seasonal component. Exponential
  smoothing with a 52-week season needs two full cycles just to initialise, which this data
  barely has; a non-seasonal ETS is included so the value of modelling the season is measured
  rather than assumed.
* **Dynamic harmonic regression** -- SARIMAX with AR(2) errors on log revenue, a constant,
  and six Fourier pairs for the annual cycle; closure weeks are handled by
  ``closure_adjusted``. The specification was chosen from four candidates (linear trend or
  not, AR or ARMA errors, 3-6 harmonics) on the same backtest folds that score it, so its
  margin over the baseline is an optimistic estimate; a linear trend term was the variant
  that failed worst, extrapolating the Q4 ramp straight through January. Fourier terms need a
  handful of parameters where a seasonal ARIMA would need 52 seasonal lags, which is the only
  way to model an annual cycle from 104 observations.

Prophet and a LightGBM-on-lags model were considered and left out. Prophet needs a Stan
toolchain in the container for a model that, on two seasons of weekly data, reduces to the
same Fourier regression; a gradient-boosted model on 52-week lags would train on about fifty
rows. ``docs/decisions.md`` records both.

Evaluation is rolling-origin: refit at every origin on data strictly before it, forecast 13
weeks (one quarter), score against what happened. Metrics are MASE (scaled by the in-sample
seasonal-naive error, so 1.0 means "no better than last year"), sMAPE, RMSE and -- the one
most forecasting write-ups skip -- empirical coverage of the 80% and 95% intervals.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

SEASON = 52
PERIOD = 365.25 / 7.0
HORIZON = 13
GROWTH_WINDOW = 13
# Every model needs a year of history plus the growth window before its first forecast.
MIN_TRAIN = SEASON + GROWTH_WINDOW + 1
FOURIER_TERMS = 6
INTERVALS = (0.80, 0.95)
MODELS = ("seasonal_naive", "seasonal_naive_growth", "ets", "harmonic_regression")
MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive",
    "seasonal_naive_growth": "Seasonal naive + YoY growth",
    "ets": "ETS (damped trend)",
    "harmonic_regression": "Harmonic regression",
}


def weekly_revenue(orders: pd.DataFrame) -> pd.Series:
    """Net revenue per week (weeks end on Sunday), dropping a trailing partial week.

    All revenue is included, null customer ids too: this is the business total the
    stakeholder budgets against, not the customer-attributed subset.
    """
    series = orders.set_index("invoice_date")["net_revenue"].resample("W-SUN").sum()
    last_day = orders["invoice_date"].max().normalize()
    if series.index[-1] > last_day:
        series = series.iloc[:-1]
    series.index.name = "week"
    series.name = "revenue"
    return series


def christmas_closure(index: pd.DatetimeIndex) -> np.ndarray:
    """1.0 for weeks that contain 25 December - 1 January, when the business is closed."""
    flags = []
    for week_end in index:
        days = pd.date_range(week_end - pd.Timedelta(days=6), week_end)
        flags.append(
            float(
                any((d.month == 12 and d.day >= 25) or (d.month == 1 and d.day == 1) for d in days)
            )
        )
    return np.asarray(flags)


def calendar_regressors(index: pd.DatetimeIndex, *, k: int = FOURIER_TERMS) -> pd.DataFrame:
    """Fourier terms for the annual cycle, plus the Christmas closure dummy.

    Computed from the calendar date alone, so future regressors are known exactly -- there is
    no forecast-the-regressor problem hiding inside the revenue forecast.
    """
    day_of_year = index.dayofyear.to_numpy(dtype=float) / 7.0
    columns = {}
    for order in range(1, k + 1):
        angle = 2.0 * np.pi * order * day_of_year / PERIOD
        columns[f"sin_{order}"] = np.sin(angle)
        columns[f"cos_{order}"] = np.cos(angle)
    columns["christmas"] = christmas_closure(index)
    return pd.DataFrame(columns, index=index)


def closure_adjusted(series: pd.Series) -> tuple[pd.Series, float]:
    """The series with closure weeks interpolated, and the closure factor to restore them.

    Closed weeks hold £0 or a part-week's takings. On a log scale those sit ten-plus units
    below every other week, and a model fitted through them inflates its error variance until
    the intervals cover everything and mean nothing. So the models are fitted to a series in
    which closure weeks are log-linearly interpolated from their neighbours, and closure weeks
    in the forecast are scaled back down by the factor history shows: mean(actual /
    interpolated) over past closure weeks.
    """
    flags = christmas_closure(series.index).astype(bool)
    if not flags.any():
        return series, 1.0
    log = pd.Series(np.log1p(series.to_numpy(dtype=float)), index=series.index)
    log[flags] = np.nan
    filled = np.expm1(log.interpolate(limit_direction="both")).to_numpy()
    values = series.to_numpy(dtype=float).copy()
    factor = float(np.mean(values[flags] / filled[flags]))
    values[flags] = filled[flags]
    return pd.Series(values, index=series.index, name=series.name), factor


def _restore_closure(result: Forecast, factor: float) -> Forecast:
    flags = christmas_closure(result.frame.index).astype(bool)
    if not flags.any() or factor == 1.0:
        return result
    frame = result.frame.copy()
    frame.loc[flags] = frame.loc[flags] * factor
    paths = None
    if result.paths is not None:
        paths = result.paths.copy()
        paths[:, flags] = paths[:, flags] * factor
    return Forecast(result.model, frame, paths)


def _future_index(series: pd.Series, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(series.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="W-SUN")


def _z(level: float) -> float:
    return float(norm.ppf(0.5 + level / 2.0))


@dataclass
class Forecast:
    """Point forecast and intervals on the revenue scale, plus optional sample paths."""

    model: str
    frame: pd.DataFrame
    paths: np.ndarray | None = field(default=None, repr=False)

    def total_interval(self, level: float = 0.80) -> tuple[float, float, float]:
        """Median and interval for the *sum* over the horizon.

        Weekly intervals cannot simply be added -- errors are correlated across weeks -- so the
        quarter total is taken from simulated paths when the model can produce them.
        """
        if self.paths is None:
            total = float(self.frame["mean"].sum())
            return total, float("nan"), float("nan")
        totals = self.paths.sum(axis=1)
        tail = (1.0 - level) / 2.0
        low, mid, high = np.quantile(totals, [tail, 0.5, 1.0 - tail])
        return float(mid), float(low), float(high)


def _frame(index, mean_log, sd_log=None, quantiles=None) -> pd.DataFrame:
    frame = pd.DataFrame(index=index)
    frame["mean"] = np.expm1(mean_log)
    for level in INTERVALS:
        tag = int(level * 100)
        if quantiles is not None:
            low, high = quantiles[level]
        else:
            z = _z(level)
            low, high = mean_log - z * sd_log, mean_log + z * sd_log
        frame[f"lo{tag}"] = np.expm1(low)
        frame[f"hi{tag}"] = np.expm1(high)
    return frame.clip(lower=0.0)


def seasonal_naive(series: pd.Series, horizon: int = HORIZON) -> Forecast:
    """Same week last year, with intervals from the empirical year-on-year log errors."""
    if len(series) < SEASON + 4:
        raise ValueError(f"Seasonal naive needs at least {SEASON + 4} weeks of history.")
    log = np.log1p(series.to_numpy(dtype=float))
    index = _future_index(series, horizon)
    steps = np.arange(horizon)
    # Week t+h maps to the week 52 steps earlier; for h > 52 it would wrap, which a 13-week
    # horizon never needs.
    mean = log[len(log) - SEASON + steps]
    residuals = log[SEASON:] - log[:-SEASON]
    quantiles = {
        level: (
            mean + np.quantile(residuals, (1 - level) / 2),
            mean + np.quantile(residuals, 1 - (1 - level) / 2),
        )
        for level in INTERVALS
    }
    rng = np.random.default_rng(0)
    paths = np.expm1(mean[None, :] + rng.choice(residuals, size=(2000, horizon)))
    return Forecast("seasonal_naive", _frame(index, mean, quantiles=quantiles), paths)


def seasonal_naive_growth(series: pd.Series, horizon: int = HORIZON) -> Forecast:
    """Same week last year, scaled by the trailing quarter's year-on-year growth.

    The planner's rule of thumb, made explicit: "last year, plus whatever growth we are
    running at". Growth is the ratio of the last 13 weeks to the same 13 weeks a year earlier,
    measured on the closure-adjusted series so a Christmas week cannot swing it. Intervals come
    from this same rule's own historical errors, not from the plain seasonal naive's.
    """
    adjusted, factor = closure_adjusted(series)
    values = adjusted.to_numpy(dtype=float)
    n = len(values)
    if n < SEASON + GROWTH_WINDOW + 1:
        raise ValueError("Growth-adjusted seasonal naive needs at least 66 weeks of history.")

    def growth_at(end: int) -> float:
        recent = values[end - GROWTH_WINDOW : end].sum()
        prior = values[end - GROWTH_WINDOW - SEASON : end - SEASON].sum()
        return recent / prior

    log = np.log(values)
    # Interval errors: the rule's own in-sample errors once there are enough of them to take
    # quantiles from; before that, the plain year-on-year log errors with their mean (the
    # growth the rule already accounts for) removed.
    residuals = np.array(
        [
            log[t] - (log[t - SEASON] + np.log(growth_at(t)))
            for t in range(SEASON + GROWTH_WINDOW, n)
        ]
    )
    if residuals.size < 12:
        yoy = log[SEASON:] - log[:-SEASON]
        residuals = yoy - yoy.mean()
    steps = np.arange(horizon)
    mean = log[n - SEASON + steps] + np.log(growth_at(n))
    quantiles = {
        level: (
            mean + np.quantile(residuals, (1 - level) / 2),
            mean + np.quantile(residuals, 1 - (1 - level) / 2),
        )
        for level in INTERVALS
    }
    rng = np.random.default_rng(0)
    paths = np.exp(mean[None, :] + rng.choice(residuals, size=(2000, horizon)))
    index = _future_index(series, horizon)
    frame = pd.DataFrame(index=index)
    frame["mean"] = np.exp(mean)
    for level in INTERVALS:
        tag = int(level * 100)
        frame[f"lo{tag}"] = np.exp(quantiles[level][0])
        frame[f"hi{tag}"] = np.exp(quantiles[level][1])
    return _restore_closure(Forecast("seasonal_naive_growth", frame, paths), factor)


def ets(series: pd.Series, horizon: int = HORIZON) -> Forecast:
    series, factor = closure_adjusted(series)
    log = pd.Series(np.log1p(series.to_numpy(dtype=float)), index=series.index)
    log.index.freq = "W-SUN"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ETSModel(log, error="add", trend="add", damped_trend=True).fit(disp=False)
        paths_log = fitted.simulate(horizon, repetitions=2000, anchor="end").to_numpy().T
    index = _future_index(series, horizon)
    mean = fitted.forecast(horizon).to_numpy()
    quantiles = {
        level: (
            np.quantile(paths_log, (1 - level) / 2, axis=0),
            np.quantile(paths_log, 1 - (1 - level) / 2, axis=0),
        )
        for level in INTERVALS
    }
    result = Forecast("ets", _frame(index, mean, quantiles=quantiles), np.expm1(paths_log))
    return _restore_closure(result, factor)


def harmonic_regression(series: pd.Series, horizon: int = HORIZON) -> Forecast:
    series, factor = closure_adjusted(series)
    log = pd.Series(np.log1p(series.to_numpy(dtype=float)), index=series.index)
    log.index.freq = "W-SUN"
    exog = calendar_regressors(log.index).drop(columns="christmas")
    index = _future_index(series, horizon)
    future_exog = calendar_regressors(index).drop(columns="christmas")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = SARIMAX(log, exog=exog, order=(2, 0, 0), trend="c").fit(disp=False)
        prediction = fitted.get_forecast(horizon, exog=future_exog)
        paths_log = fitted.simulate(
            horizon, repetitions=2000, anchor="end", exog=future_exog
        ).to_numpy()
    paths_log = paths_log.reshape(horizon, -1).T
    mean = prediction.predicted_mean.to_numpy()
    quantiles = {}
    for level in INTERVALS:
        bounds = prediction.conf_int(alpha=1 - level).to_numpy()
        quantiles[level] = (bounds[:, 0], bounds[:, 1])
    result = Forecast(
        "harmonic_regression", _frame(index, mean, quantiles=quantiles), np.expm1(paths_log)
    )
    return _restore_closure(result, factor)


FORECASTERS = {
    "seasonal_naive": seasonal_naive,
    "seasonal_naive_growth": seasonal_naive_growth,
    "ets": ets,
    "harmonic_regression": harmonic_regression,
}


def forecast(series: pd.Series, model: str, horizon: int = HORIZON) -> Forecast:
    if model not in FORECASTERS:
        raise ValueError(f"Unknown model {model!r}; choose from {', '.join(FORECASTERS)}.")
    return FORECASTERS[model](series, horizon)


# --------------------------------------------------------------------------------------
# Backtesting
# --------------------------------------------------------------------------------------


def mase(actual: np.ndarray, predicted: np.ndarray, history: np.ndarray, m: int = SEASON) -> float:
    scale = float(np.mean(np.abs(history[m:] - history[:-m])))
    return float(np.mean(np.abs(actual - predicted)) / scale) if scale > 0 else float("nan")


def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual) + np.abs(predicted)
    ratio = np.divide(
        2.0 * np.abs(actual - predicted),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator > 0,
    )
    return float(np.mean(ratio))


def rolling_origins(n: int, *, min_train: int = MIN_TRAIN, horizon: int = HORIZON, step: int = 3):
    """Origins (training lengths) for rolling-origin evaluation, oldest first."""
    origins = list(range(min_train, n - horizon + 1, step))
    if not origins:
        raise ValueError("Series too short for even one backtest fold.")
    return origins


def backtest(
    series: pd.Series,
    *,
    models: tuple[str, ...] = MODELS,
    horizon: int = HORIZON,
    step: int = 3,
    min_train: int = MIN_TRAIN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling-origin evaluation. Returns (per-fold scores, every forecast row)."""
    values = series.to_numpy(dtype=float)
    fold_rows, forecast_rows = [], []
    for fold, origin in enumerate(
        rolling_origins(len(series), min_train=min_train, horizon=horizon, step=step)
    ):
        history = series.iloc[:origin]
        actual = values[origin : origin + horizon]
        for model in models:
            result = forecast(history, model, horizon)
            frame = result.frame
            predicted = frame["mean"].to_numpy()
            row = {
                "fold": fold,
                "origin": history.index[-1],
                "model": model,
                "mase": mase(actual, predicted, history.to_numpy(dtype=float)),
                "smape": smape(actual, predicted),
                "rmse": float(np.sqrt(np.mean((actual - predicted) ** 2))),
                "total_error_pct": float((predicted.sum() - actual.sum()) / actual.sum()),
            }
            for level in INTERVALS:
                tag = int(level * 100)
                inside = (actual >= frame[f"lo{tag}"].to_numpy()) & (
                    actual <= frame[f"hi{tag}"].to_numpy()
                )
                row[f"coverage_{tag}"] = float(inside.mean())
            fold_rows.append(row)
            forecast_rows.append(
                frame.assign(
                    fold=fold, model=model, actual=actual, step=np.arange(1, horizon + 1)
                ).reset_index(names="week")
            )
    return pd.DataFrame(fold_rows), pd.concat(forecast_rows, ignore_index=True)


def scoreboard(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric across folds, with MASE relative to the seasonal-naive baseline."""
    metric_columns = ["mase", "smape", "rmse", "total_error_pct", "coverage_80", "coverage_95"]
    board = folds.groupby("model")[metric_columns].mean()
    board["abs_total_error_pct"] = (
        folds.assign(abs_total=folds["total_error_pct"].abs()).groupby("model")["abs_total"].mean()
    )
    board["folds"] = folds.groupby("model").size()
    if "seasonal_naive" in board.index:
        board["mase_vs_naive_pct"] = (
            board["mase"] / board.loc["seasonal_naive", "mase"] - 1.0
        ) * 100
    board["label"] = [MODEL_LABELS.get(name, name) for name in board.index]
    return board.sort_values("mase").reset_index()
