"""Phase 6 runner: backtest every forecaster, pick one on evidence, forecast next quarter.

The selection rule is written down before the numbers are read: the lowest mean MASE across
rolling-origin folds wins, *unless* its 80% interval covers less than 70% of outcomes -- an
interval that misses one week in three is not something to put in front of a finance team,
however good the point forecast. The baseline is always reported alongside, and the margin
over it is stated in plain words, including when there is none.

Outputs:
    reports/forecast.json                       scoreboard, per-fold scores, chosen model
    reports/figures/forecast_*.png              backtest and next-quarter charts
    artifacts/forecast/*.parquet                weekly history, backtests, forecasts (dashboard)

Usage:
    uv run python -m hub.models.forecast_report
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from hub.analytics.data import GOLD_DIR, PROJECT_ROOT, load_table
from hub.analytics.segment_report import COLORS, _json_safe
from hub.models import forecasting as fc

REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "forecast"
MIN_COVERAGE_80 = 0.70


def choose_model(board: pd.DataFrame) -> tuple[str, str]:
    """Apply the pre-stated selection rule; return the model and the reason in words."""
    eligible = board.loc[board["coverage_80"] >= MIN_COVERAGE_80]
    if eligible.empty:
        return (
            "seasonal_naive",
            "No model's 80% interval reached 70% coverage; the baseline is kept.",
        )
    winner = eligible.sort_values("mase").iloc[0]
    baseline = board.set_index("model").loc["seasonal_naive"]
    if winner["model"] == "seasonal_naive":
        return "seasonal_naive", "No model beat the seasonal-naive baseline on MASE."
    margin = (1.0 - winner["mase"] / baseline["mase"]) * 100.0
    return (
        str(winner["model"]),
        f"{winner['label']} has the lowest MASE ({winner['mase']:.3f}, {margin:.1f}% below "
        f"seasonal naive) with 80% interval coverage of {winner['coverage_80']:.0%}.",
    )


def _plot_backtest(series: pd.Series, rows: pd.DataFrame, model: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(series.index, series.to_numpy() / 1e3, color="#333333", linewidth=1.2, label="actual")
    subset = rows.loc[rows["model"] == model]
    for index, (_, fold) in enumerate(subset.groupby("fold")):
        ax.plot(
            fold["week"],
            fold["mean"] / 1e3,
            color=COLORS[0],
            alpha=0.8,
            linewidth=1,
            label="13-week forecasts from each origin" if index == 0 else None,
        )
        ax.fill_between(
            fold["week"], fold["lo80"] / 1e3, fold["hi80"] / 1e3, color=COLORS[0], alpha=0.06
        )
    ax.set(ylabel="Weekly revenue (£k)", title=f"Rolling-origin backtest: {fc.MODEL_LABELS[model]}")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_forecast(series: pd.Series, result: fc.Forecast, path: Path) -> None:
    history = series.iloc[-60:]
    frame = result.frame
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(history.index, history.to_numpy() / 1e3, color="#333333", linewidth=1.2, label="actual")
    ax.plot(frame.index, frame["mean"] / 1e3, color=COLORS[0], linewidth=1.6, label="forecast")
    ax.fill_between(
        frame.index,
        frame["lo95"] / 1e3,
        frame["hi95"] / 1e3,
        color=COLORS[0],
        alpha=0.12,
        label="95% interval",
    )
    ax.fill_between(
        frame.index,
        frame["lo80"] / 1e3,
        frame["hi80"] / 1e3,
        color=COLORS[0],
        alpha=0.22,
        label="80% interval",
    )
    ax.set(ylabel="Weekly revenue (£k)", title=f"Next 13 weeks: {fc.MODEL_LABELS[result.model]}")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_scoreboard(board: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].barh(board["label"], board["mase"], color=COLORS[0])
    axes[0].axvline(
        board.set_index("model").loc["seasonal_naive", "mase"],
        color="#c0504d",
        linestyle="--",
        linewidth=1,
    )
    axes[0].set_title("MASE (lower is better)")
    axes[1].barh(board["label"], board["coverage_80"], color=COLORS[3])
    axes[1].axvline(0.8, color="#c0504d", linestyle="--", linewidth=1)
    axes[1].set(title="80% interval coverage (target 0.8)", xlim=(0, 1))
    for ax in axes:
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(
    gold_dir: Path = GOLD_DIR, reports_dir: Path = REPORTS_DIR, artifact_dir: Path = ARTIFACT_DIR
) -> dict[str, Any]:
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    series = fc.weekly_revenue(load_table("fact_orders", gold_dir))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        folds, rows = fc.backtest(series)
        board = fc.scoreboard(folds)
        chosen, reason = choose_model(board)
        forecasts = {model: fc.forecast(series, model) for model in fc.MODELS}

    _, closure_factor = fc.closure_adjusted(series)
    result = forecasts[chosen]
    total, low80, high80 = result.total_interval(0.80)
    _, low95, high95 = result.total_interval(0.95)
    same_quarter_last_year = float(series.iloc[-fc.SEASON : -fc.SEASON + fc.HORIZON].sum())

    _plot_backtest(series, rows, chosen, figures_dir / "forecast_backtest.png")
    _plot_forecast(series, result, figures_dir / "forecast_next_quarter.png")
    _plot_scoreboard(board, figures_dir / "forecast_scoreboard.png")

    series.rename("revenue").reset_index().to_parquet(
        artifact_dir / "weekly_revenue.parquet", index=False
    )
    rows.to_parquet(artifact_dir / "backtest.parquet", index=False)
    pd.concat(
        [f.frame.assign(model=name).reset_index(names="week") for name, f in forecasts.items()],
        ignore_index=True,
    ).to_parquet(artifact_dir / "forecasts.parquet", index=False)
    board.to_parquet(artifact_dir / "scoreboard.parquet", index=False)

    totals = {}
    for name, f in forecasts.items():
        mid, lo, hi = f.total_interval(0.80)
        totals[name] = {"median": mid, "lo80": lo, "hi80": hi}

    output = {
        "series": {
            "weeks": len(series),
            "first_week": series.index[0],
            "last_week": series.index[-1],
            "mean_weekly_revenue": float(series.mean()),
            "christmas_closure_factor": closure_factor,
        },
        "backtest": {
            "horizon_weeks": fc.HORIZON,
            "folds": int(folds["fold"].nunique()),
            "first_origin": folds["origin"].min(),
            "last_origin": folds["origin"].max(),
            "scoreboard": board.to_dict(orient="records"),
            "per_fold": folds.to_dict(orient="records"),
        },
        "selection": {
            "rule": (
                "Lowest mean MASE among models whose 80% interval covers at least "
                f"{MIN_COVERAGE_80:.0%} of backtest outcomes."
            ),
            "chosen": chosen,
            "reason": reason,
        },
        "next_quarter": {
            "model": chosen,
            "weeks": [str(week.date()) for week in result.frame.index],
            "weekly": result.frame.reset_index(names="week").to_dict(orient="records"),
            "total_median": total,
            "total_lo80": low80,
            "total_hi80": high80,
            "total_lo95": low95,
            "total_hi95": high95,
            "same_weeks_last_year": same_quarter_last_year,
            "change_vs_last_year": total / same_quarter_last_year - 1.0,
            "all_models": totals,
        },
    }
    output = _json_safe(output)
    (reports_dir / "forecast.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = run()
    print("[forecast] backtest scoreboard (mean over folds):")
    for row in output["backtest"]["scoreboard"]:
        print(
            f"  {row['label']:<30} MASE {row['mase']:.3f}  sMAPE {row['smape']:.3f}  "
            f"80% cover {row['coverage_80']:.0%}  95% cover {row['coverage_95']:.0%}"
        )
    quarter = output["next_quarter"]
    print(f"[forecast] {output['selection']['reason']}")
    print(
        f"[forecast] next 13 weeks: £{quarter['total_median']:,.0f} "
        f"(80% £{quarter['total_lo80']:,.0f} to £{quarter['total_hi80']:,.0f})"
    )


if __name__ == "__main__":
    main()
