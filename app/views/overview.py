"""Executive overview: trading KPIs with period-over-period change, trend and top movers."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hubui import data, theme

theme.header(
    "Executive overview",
    "How is the business trading?",
    "Net revenue after returns, by month. Filters apply to every number and chart on this page.",
)

monthly = data.monthly()
months = sorted(monthly["month"].unique())
complete = [m for m in months if pd.Timestamp(m) + pd.offsets.MonthEnd(0) <= data.DATA_THROUGH]

with st.container(border=True):
    left, right, toggle = st.columns([3, 3, 1.4])
    window = left.select_slider(
        "Period",
        options=complete,
        value=(complete[-12], complete[-1]),
        format_func=lambda m: pd.Timestamp(m).strftime("%b %Y"),
    )
    chosen = right.multiselect(
        "Countries", data.countries(), placeholder="All countries", max_selections=8
    )
    include_partial = toggle.toggle("Include Dec 2011", help="Data ends on 9 Dec 2011.")

start, end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
if include_partial:
    end = pd.Timestamp(months[-1])

if chosen:
    frame = monthly.loc[monthly["country"].isin(chosen)]
    frame = frame.groupby("month", as_index=False)[
        ["net_revenue", "gross_revenue", "orders", "customers", "new_customers"]
    ].sum()
    scope = ", ".join(chosen)
    st.caption("Customer counts are summed across the selected countries.")
else:
    frame = monthly.loc[monthly["country"] == "All"].drop(columns="country")
    scope = "all countries"

span = len(pd.period_range(start, end, freq="M"))
current = frame.loc[frame["month"].between(start, end)]
prior_start = start - pd.DateOffset(years=1)
prior_end = end - pd.DateOffset(years=1)
prior = frame.loc[frame["month"].between(prior_start, prior_end)]
has_prior = len(prior) == span


# Customers already trading when the data begins look "new" in its first months, so a
# new-customer comparison against that stretch would show a fall that is not real.
censored_until = pd.Timestamp(months[0]) + pd.DateOffset(months=3)
new_comparable = prior_start >= censored_until


def change(column: str) -> float | None:
    if not has_prior or prior[column].sum() == 0:
        return None
    if column == "new_customers" and not new_comparable:
        return None
    return current[column].sum() / prior[column].sum() - 1


revenue = current["net_revenue"].sum()
orders = current["orders"].sum()
aov = revenue / orders if orders else float("nan")
prior_aov = prior["net_revenue"].sum() / prior["orders"].sum() if has_prior else float("nan")
note = "vs same months last year" if has_prior else "no prior-year data for this window"
theme.kpi_row(
    [
        theme.kpi("Net revenue", theme.gbp(revenue), note, change("net_revenue")),
        theme.kpi("Orders", f"{orders:,}", note, change("orders")),
        theme.kpi(
            "Average order value",
            theme.gbp(aov),
            note,
            (aov / prior_aov - 1) if has_prior else None,
        ),
        theme.kpi("New customers", f"{current['new_customers'].sum():,}",
                  note if new_comparable else "prior year overlaps the start of the data",
                  change("new_customers")),
    ]
)  # fmt: skip

delta = change("net_revenue")
if delta is not None:
    best = current.loc[current["net_revenue"].idxmax()]
    theme.callout(
        f"Across {scope}, net revenue for {start:%b %Y} - {end:%b %Y} is "
        f"<b>{theme.gbp(revenue)}</b>, {'up' if delta >= 0 else 'down'} "
        f"<b>{abs(delta):.1%}</b> on the same months a year earlier. The strongest month was "
        f"{pd.Timestamp(best['month']):%B %Y} at {theme.gbp(best['net_revenue'])}."
    )

st.write("")
trend, mix = st.columns([3, 2])
with trend:
    fig = go.Figure()
    shown = frame.loc[frame["month"] <= end]
    fig.add_scatter(
        x=shown["month"],
        y=shown["net_revenue"],
        name="Net revenue",
        mode="lines",
        line={"color": theme.CATEGORICAL[0], "width": 2},
        hovertemplate="%{x|%b %Y}: £%{y:,.0f}<extra></extra>",
    )
    fig.add_vrect(
        x0=start - pd.Timedelta(days=15),
        x1=end + pd.Timedelta(days=15),
        fillcolor=theme.ACCENT,
        opacity=0.07,
        line_width=0,
    )
    fig.update_layout(
        title="Monthly net revenue (selected period shaded)",
        height=360,
        showlegend=False,
        yaxis_tickprefix="£",
        yaxis_tickformat="~s",
    )
    st.plotly_chart(fig, width="stretch")
with mix:
    returning = current["customers"] - current["new_customers"]
    fig = go.Figure()
    fig.add_bar(
        x=current["month"], y=returning, name="Returning", marker_color=theme.CATEGORICAL[0]
    )
    fig.add_bar(
        x=current["month"],
        y=current["new_customers"],
        name="New",
        marker_color=theme.CATEGORICAL[1],
    )
    fig.update_layout(
        barmode="stack",
        title="Active customers: returning vs new",
        height=360,
        xaxis_tickformat="%b %y",
    )
    st.plotly_chart(fig, width="stretch")  # fmt: skip

st.subheader("Top movers")
st.caption(
    "Products with the largest revenue change against the same months a year earlier "
    "(the 1,000 largest products, selected countries)."
)
products = data.products()
if chosen:
    products = products.loc[products["country"].isin(chosen)]
if has_prior:
    now = (
        products.loc[products["month"].between(start, end)]
        .groupby(["stock_code", "description"])["revenue"]
        .sum()
    )
    then = (
        products.loc[products["month"].between(prior_start, prior_end)]
        .groupby(["stock_code", "description"])["revenue"]
        .sum()
    )
    movers = pd.concat({"This period": now, "Year earlier": then}, axis=1).fillna(0.0)
    movers["Change"] = movers["This period"] - movers["Year earlier"]
    movers = movers.round(0)
    movers = movers.reset_index().rename(columns={"stock_code": "Code", "description": "Product"})
    config = {
        col: st.column_config.NumberColumn(f"{col} (£)", format="localized")
        for col in ("This period", "Year earlier", "Change")
    }
    up, down = st.columns(2)
    up.markdown("**Growing**")
    up.dataframe(
        movers.nlargest(8, "Change"), hide_index=True, column_config=config, width="stretch"
    )
    down.markdown("**Declining**")
    down.dataframe(movers.nsmallest(8, "Change"), hide_index=True, column_config=config,
                   width="stretch")  # fmt: skip
else:
    st.info("Pick a period that starts on or after December 2010 to compare with a year earlier.")

with st.expander("Monthly table"):
    st.dataframe(
        current.assign(month=current["month"].dt.strftime("%b %Y")),
        hide_index=True,
        width="stretch",
    )
