"""Segments: where value and risk sit, and the play for each group."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hubui import data, theme

theme.header(
    "Segments",
    "Where is the value, and where is the risk?",
    "Five behavioural segments from clustering on recency, frequency, value, tenure and returns, "
    "scored for every customer on 1 Dec 2011.",
)

scored = data.scored()
strategy = data.segment_strategy().set_index("segment")

with st.container(border=True):
    a, b = st.columns(2)
    chosen = a.multiselect("Countries", data.countries(), placeholder="All countries")
    bands = b.multiselect("Risk band", ["high", "medium", "low"], placeholder="All risk bands")
frame = scored
if chosen:
    frame = frame.loc[frame["country"].isin(chosen)]
if bands:
    frame = frame.loc[frame["risk_band"].isin(bands)]
if frame.empty:
    st.warning("No customers match these filters.")
    st.stop()

frame = frame.assign(at_risk=frame["p_churn"] * frame["expected_spend_if_active"])
summary = (
    frame.groupby("segment")
    .agg(
        customers=("customer_id", "size"),
        churn=("p_churn", "mean"),
        value=("expected_revenue_90d", "sum"),
        at_risk=("at_risk", "sum"),
        recency=("recency_days", "median"),
        orders=("frequency", "median"),
        lifetime=("gross_revenue", "median"),
    )
    .reindex([s for s in theme.SEGMENT_ORDER if s in set(frame["segment"])])
)  # fmt: skip
summary["value_share"] = summary["value"] / summary["value"].sum()
summary["per_customer"] = summary["value"] / summary["customers"]

theme.kpi_row(
    [
        theme.kpi("Customers", f"{len(frame):,}", "after filters"),
        theme.kpi("Expected revenue, 90 days", theme.gbp(summary["value"].sum())),
        theme.kpi("Revenue at risk", theme.gbp(summary["at_risk"].sum()),
                  "P(churn) x spend if retained"),
        theme.kpi("Mean churn risk", f"{frame['p_churn'].mean():.1%}"),
    ]
)  # fmt: skip
top = summary["value_share"].idxmax()
theme.callout(
    f"<b>{top}</b> hold {summary.loc[top, 'value_share']:.0%} of expected 90-day revenue with "
    f"{summary.loc[top, 'customers']:,} customers. The largest pool of revenue at risk is in "
    f"<b>{summary['at_risk'].idxmax()}</b> ({theme.gbp(summary['at_risk'].max())})."
)

left, right = st.columns(2)
with left:
    stacked = (
        frame.groupby(["segment", "risk_band"])["expected_revenue_90d"].sum().unstack(fill_value=0)
    )
    fig = go.Figure()
    for band in ("low", "medium", "high"):
        if band in stacked:
            fig.add_bar(
                y=stacked.index,
                x=stacked[band],
                name=f"{band} risk",
                orientation="h",
                marker={"color": theme.STATUS[band], "line": {"color": "#ffffff", "width": 2}},
                hovertemplate="%{y}: £%{x:,.0f}<extra>" + band + " risk</extra>",
            )
    fig.update_layout(
        barmode="stack",
        title="Expected 90-day revenue by segment and risk",
        height=360,
        xaxis_tickprefix="£",
        xaxis_tickformat="~s",
        yaxis={"categoryorder": "array", "categoryarray": list(reversed(summary.index))},
        hovermode="closest",
    )
    st.plotly_chart(fig, width="stretch")  # fmt: skip
with right:
    shares = pd.DataFrame(
        {
            "Share of customers": summary["customers"] / summary["customers"].sum(),
            "Share of 90-day revenue": summary["value_share"],
        }
    )
    fig = go.Figure()
    for i, column in enumerate(shares.columns):
        fig.add_bar(
            y=shares.index,
            x=shares[column],
            name=column,
            orientation="h",
            marker={"color": theme.CATEGORICAL[i], "line": {"color": "#ffffff", "width": 2}},
            text=shares[column].map("{:.0%}".format),
            textposition="outside",
            hovertemplate="%{y}: %{x:.1%}<extra>" + column + "</extra>",
        )
    fig.update_layout(
        barmode="group",
        title="Who the customers are vs where the revenue is",
        height=360,
        xaxis_tickformat=".0%",
        xaxis_range=[0, min(1.0, float(shares.to_numpy().max()) * 1.2)],
        yaxis={"categoryorder": "array", "categoryarray": list(reversed(summary.index))},
        hovermode="closest",
    )
    st.plotly_chart(fig, width="stretch")

st.subheader("The play for each segment")
table = summary.join(strategy[["action"]], how="left").reset_index()
st.dataframe(
    pd.DataFrame(
        {
            "Segment": table["segment"],
            "Customers": table["customers"],
            "Share of 90-day value": table["value_share"],
            "Mean churn risk": table["churn"],
            "Median days since order": table["recency"],
            "Median orders": table["orders"],
            "Median lifetime spend (£)": table["lifetime"].round(0),
            "Action": table["action"],
        }
    ),
    hide_index=True,
    width="stretch",
    column_config={
        "Share of 90-day value": st.column_config.ProgressColumn(
            format="percent", min_value=0, max_value=1
        ),
        "Customers": st.column_config.NumberColumn(format="localized"),
        "Mean churn risk": st.column_config.NumberColumn(format="percent"),
        "Median lifetime spend (£)": st.column_config.NumberColumn(format="localized"),
        "Action": st.column_config.TextColumn(width="large"),
    },
)
