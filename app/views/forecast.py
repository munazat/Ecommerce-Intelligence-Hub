"""Revenue forecast: next quarter with intervals, and the backtest behind the model choice."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hubui import data, theme

theme.header(
    "Revenue forecast",
    "What will the next 13 weeks bring?",
    "Weekly net revenue. Every candidate model was backtested on rolling origins against a "
    "seasonal-naive baseline before one was chosen.",
)

tables = data.forecast_tables()
weekly, forecasts = tables["weekly_revenue"], tables["forecasts"]
backtest, scoreboard = tables["backtest"], tables["scoreboard"]
selection = data.report("forecast")["selection"]
labels = dict(zip(scoreboard["model"], scoreboard["label"], strict=True))

model = st.segmented_control(
    "Model",
    list(labels),
    default=selection["chosen"],
    format_func=lambda m: labels[m] + (" ★" if m == selection["chosen"] else ""),
)
model = model or selection["chosen"]
future = forecasts.loc[forecasts["model"] == model]
score = scoreboard.set_index("model").loc[model]
last_year = weekly.set_index("week")["revenue"].reindex(future["week"] - pd.Timedelta(weeks=52))

quarter = data.report("forecast")["next_quarter"]
if model == quarter["model"]:
    # The published number: the median of the quarter total, with its own interval, so the
    # dashboard and the PDF brief always quote the same figure.
    total = quarter["total_median"]
    total_note = f"80% range {theme.gbp(quarter['total_lo80'])}-{theme.gbp(quarter['total_hi80'])}"
    change = quarter["change_vs_last_year"]
else:
    total = future["mean"].sum()
    total_note = "sum of weekly forecasts"
    change = total / last_year.sum() - 1
gain = score["mase_vs_naive_pct"]
mase_note = (
    "the baseline"
    if model == "seasonal_naive"
    else f"{abs(gain):.1f}% {'better' if gain < 0 else 'worse'} than seasonal naive"
)
theme.kpi_row(
    [
        theme.kpi("Next 13 weeks", theme.gbp(total), f"vs last year · {total_note}", change),
        theme.kpi("Backtest MASE", f"{score['mase']:.3f}", mase_note),
        theme.kpi("80% interval coverage", f"{score['coverage_80']:.0%}", "target 80%"),
        theme.kpi("95% interval coverage", f"{score['coverage_95']:.0%}", "target 95%"),
    ]
)
theme.callout(f"<b>Selection rule.</b> {selection['rule']} {selection['reason']}")
naive_total = quarter.get("all_models", {}).get("seasonal_naive")
if naive_total and "seasonal_naive" in scoreboard["model"].to_numpy():
    board = scoreboard.set_index("model")
    naive, chosen = board.loc["seasonal_naive"], board.loc[selection["chosen"]]
    if naive["abs_total_error_pct"] < chosen["abs_total_error_pct"]:
        st.caption(
            f"{labels[selection['chosen']]} was chosen for the week-by-week shape. For the "
            f'quarter total, "same weeks last year" was closer in the backtest (off by '
            f"{naive['abs_total_error_pct']:.1%} on average, against "
            f"{chosen['abs_total_error_pct']:.1%}): it says "
            f"{theme.gbp(naive_total['median'])} (80% range {theme.gbp(naive_total['lo80'])}-"
            f"{theme.gbp(naive_total['hi80'])}). Its weekly 80% ranges held the outcome only "
            f"{naive['coverage_80']:.0%} of the time, so treat that range as too narrow; the "
            f"chosen model's held it {chosen['coverage_80']:.0%} of the time, so its range is "
            "too wide."
        )

history = weekly.loc[weekly["week"] >= weekly["week"].max() - pd.Timedelta(weeks=60)]
fig = go.Figure()
band = theme.CATEGORICAL[0]
fig.add_scatter(
    x=pd.concat([future["week"], future["week"][::-1]]),
    y=pd.concat([future["hi95"], future["lo95"][::-1]]),
    fill="toself",
    fillcolor="rgba(37,125,224,0.12)",
    line={"width": 0},
    name="95% interval",
    hoverinfo="skip",
)
fig.add_scatter(
    x=pd.concat([future["week"], future["week"][::-1]]),
    y=pd.concat([future["hi80"], future["lo80"][::-1]]),
    fill="toself",
    fillcolor="rgba(37,125,224,0.25)",
    line={"width": 0},
    name="80% interval",
    hoverinfo="skip",
)
fig.add_scatter(
    x=history["week"], y=history["revenue"], name="Actual", line={"color": theme.INK, "width": 2}
)
fig.add_scatter(
    x=future["week"], y=future["mean"], name="Forecast", line={"color": band, "width": 2}
)
fig.update_layout(
    height=420,
    yaxis_tickprefix="£",
    yaxis_tickformat="~s",
    title="Weekly net revenue: last 60 weeks and the next 13",
)
st.plotly_chart(fig, width="stretch")  # fmt: skip
st.caption(
    "The dip at the turn of the year is the Christmas closure, which the model learns from two "
    "previous years rather than treating as a collapse in demand."
)

left, right = st.columns([3, 2])
with left:
    st.subheader("Backtest")
    fold = backtest.loc[backtest["model"] == model]
    folds = sorted(fold["fold"].unique())
    pick = st.select_slider("Forecast origin", folds, value=folds[-1],
                            format_func=lambda f: f"fold {f}")  # fmt: skip
    one = fold.loc[fold["fold"] == pick]
    fig = go.Figure()
    fig.add_scatter(
        x=pd.concat([one["week"], one["week"][::-1]]),
        y=pd.concat([one["hi80"], one["lo80"][::-1]]),
        fill="toself",
        fillcolor="rgba(37,125,224,0.2)",
        line={"width": 0},
        name="80% interval",
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=one["week"], y=one["actual"], name="Actual", line={"color": theme.INK, "width": 2}
    )
    fig.add_scatter(
        x=one["week"],
        y=one["mean"],
        name="Forecast made at origin",
        line={"color": band, "width": 2},
    )
    fig.update_layout(height=340, yaxis_tickprefix="£", yaxis_tickformat="~s")
    st.plotly_chart(fig, width="stretch")  # fmt: skip
with right:
    st.subheader("Scoreboard")
    st.dataframe(
        scoreboard[["label", "mase", "smape", "coverage_80", "coverage_95"]].round(3),
        hide_index=True,
        width="stretch",
        column_config={
            "label": "Model",
            "mase": st.column_config.NumberColumn("MASE", help="Below 1 beats a naive forecast"),
            "smape": st.column_config.NumberColumn("sMAPE", format="percent"),
            "coverage_80": st.column_config.NumberColumn("80% cover", format="percent"),
            "coverage_95": st.column_config.NumberColumn("95% cover", format="percent"),
        },
    )
    st.caption(
        f"{int(score['folds'])} rolling origins, 13-week horizon. Lower MASE is better; coverage "
        "close to the nominal level means the intervals can be planned against."
    )
