"""Cohorts & retention: who comes back, and how much of their spend survives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hubui import data, theme

theme.header(
    "Cohorts & retention",
    "Do customers come back?",
    "Customers grouped by the month of their first order. Cells that have not happened yet "
    "inside the data are blank, never zero.",
)

cohorts = data.cohorts()
metrics = {
    "Customer retention": "retention",
    "Revenue retention (vs month 0 spend)": "revenue_retention",
    "Revenue per original customer (Â£)": "revenue_per_customer",
}

with st.container(border=True):
    a, b, c = st.columns([2, 3, 2])
    market = a.selectbox("Market", ["All", "United Kingdom", "International"])
    metric_label = b.selectbox("Measure", list(metrics))
    horizon = c.slider("Months after first order", 3, 23, 12)

metric = metrics[metric_label]
subset = cohorts.loc[(cohorts["market"] == market) & (cohorts["metric"] == metric)]
matrix = subset.pivot(index="cohort", columns="months_since", values="value").sort_index()
matrix = matrix.loc[:, [c for c in matrix.columns if c <= horizon]]
sizes = (
    cohorts.loc[(cohorts["market"] == market) & (cohorts["metric"] == "cohort_size")]
    .set_index("cohort")["value"]
    .astype(int)
)
first = matrix.index[0]

retention = cohorts.loc[(cohorts["market"] == market) & (cohorts["metric"] == "retention")]
retention = retention.loc[retention["cohort"] != first]
month3 = retention.loc[retention["months_since"] == 3]
weights = sizes.reindex(month3["cohort"]).to_numpy()
pooled3 = float((month3["value"].to_numpy() * weights).sum() / weights.sum())
month1 = retention.loc[retention["months_since"] == 1]
w1 = sizes.reindex(month1["cohort"]).to_numpy()
pooled1 = float((month1["value"].to_numpy() * w1).sum() / w1.sum())

theme.kpi_row(
    [
        theme.kpi("Cohorts", f"{len(matrix) - 1}", "acquisition months (first excluded)"),
        theme.kpi("New customers", f"{int(sizes.drop(first).sum()):,}", f"market: {market}"),
        theme.kpi("Back in month 1", f"{pooled1:.1%}", "size-weighted across cohorts"),
        theme.kpi("Back in month 3", f"{pooled3:.1%}", "size-weighted across cohorts"),
    ]
)
theme.callout(
    f"The {pd.Timestamp(first):%b %Y} cohort is <b>left-censored</b>: it contains everyone "
    "already trading when the data begins, not genuinely new customers, so it is shown but "
    "excluded from the averages."
)

is_pct = metric != "revenue_per_customer"
labels = [f"{pd.Timestamp(c):%b %Y} (n={sizes.get(c, 0):,})" for c in matrix.index]
text = matrix.map(lambda v: "" if pd.isna(v) else (f"{v:.0%}" if is_pct else f"Â£{v:,.0f}"))
z = matrix.copy()
if metric == "retention":
    z[0] = np.nan  # month 0 is 100% by definition and would flatten the colour scale
fig = go.Figure(
    go.Heatmap(
        z=z.to_numpy(),
        x=[f"M{c}" for c in matrix.columns],
        y=labels,
        text=text.to_numpy(),
        texttemplate="%{text}",
        textfont={"size": 10},
        colorscale=[[i / (len(theme.SEQUENTIAL) - 1), c] for i, c in enumerate(theme.SEQUENTIAL)],
        hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
        xgap=2,
        ygap=2,
        colorbar={"title": "", "tickformat": ".0%" if is_pct else "Â£,.0f", "thickness": 10},
    )
)
fig.update_layout(
    title=metric_label,
    height=max(420, 24 * len(matrix) + 80),
    yaxis={"autorange": "reversed", "gridcolor": "rgba(0,0,0,0)"},
    xaxis={"side": "top", "gridcolor": "rgba(0,0,0,0)"},
    hovermode="closest",
)
st.plotly_chart(fig, width="stretch")

st.subheader("Retention curves")
options = [c for c in matrix.index if c != first]
default = [options[0], options[len(options) // 2], options[-6]] if len(options) > 6 else options
picked = st.multiselect(
    "Compare cohorts",
    options,
    default=default,
    max_selections=4,
    format_func=lambda c: f"{pd.Timestamp(c):%b %Y}",
)
curves = retention.pivot(index="cohort", columns="months_since", values="value")
curves = curves.loc[:, [c for c in curves.columns if 1 <= c <= horizon]]
average = (curves.mul(sizes.reindex(curves.index), axis=0).sum() /
           curves.notna().mul(sizes.reindex(curves.index), axis=0).sum())  # fmt: skip
fig = go.Figure()
fig.add_scatter(
    x=average.index,
    y=average.values,
    name="Size-weighted average",
    line={"color": theme.INK, "width": 2, "dash": "dot"},
)
for i, cohort in enumerate(picked):
    fig.add_scatter(
        x=curves.columns,
        y=curves.loc[cohort],
        name=f"{pd.Timestamp(cohort):%b %Y}",
        line={"color": theme.CATEGORICAL[i], "width": 2},
        connectgaps=False,
    )
fig.update_layout(
    height=380,
    yaxis_tickformat=".0%",
    xaxis_title="Months after first order",
    yaxis_title="Share of cohort ordering",
)
st.plotly_chart(fig, width="stretch")  # fmt: skip
st.caption(
    "Retention here means the share of a cohort that placed at least one order in that month; "
    "it can rise again after a dip because customers return seasonally (giftware peaks in Q4)."
)
