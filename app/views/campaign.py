"""Campaign optimizer: a budget in, a list of customers and an expected return out."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from hub.decision import experiments, targeting
from hubui import data, theme

theme.header(
    "Campaign optimizer",
    "I have a budget. Whom do I contact?",
    "Each customer is worth contacting when the margin from saving them outweighs the vouchers "
    "given to people who would have bought anyway and the cost of the contact.",
)

scored = data.scored()

with st.sidebar:
    st.markdown("#### Campaign assumptions")
    margin = st.slider("Gross margin", 0.20, 0.70, 0.40, 0.05, format="%.2f")
    discount = st.slider("Voucher value", 0.0, 0.30, 0.10, 0.01, format="%.2f")
    contact_cost = st.slider("Cost per contact (£)", 0.0, 10.0, 3.0, 0.5)
    save_rate = st.slider(
        "Save rate",
        0.01,
        0.40,
        0.15,
        0.01,
        format="%.2f",
        help="Share of would-be churners the contact wins back. An assumption until a "
        "randomised holdout measures it.",
    )
    redemption = st.slider("Voucher use by non-churners", 0.0, 1.0, 0.30, 0.05, format="%.2f")

if discount >= margin:
    st.error("The voucher is worth more than the margin, so every save loses money.")
    st.stop()
assumptions = targeting.CampaignAssumptions(margin, discount, contact_cost, save_rate, redemption)

with st.container(border=True):
    a, b, c = st.columns([2, 3, 3])
    budget = a.number_input("Budget (£)", min_value=0, value=5_000, step=500)
    segments = b.multiselect("Segments", theme.SEGMENT_ORDER, placeholder="All segments")
    countries = c.multiselect("Countries", data.countries(), placeholder="All countries")
frame = scored
if segments:
    frame = frame.loc[frame["segment"].isin(segments)]
if countries:
    frame = frame.loc[frame["country"].isin(countries)]
frame = frame.reset_index(drop=True)
if frame.empty:
    st.warning("No customers match these filters.")
    st.stop()

p, spend = frame["p_churn"].to_numpy(), frame["expected_spend_if_active"].to_numpy()
plan = targeting.allocate_budget(p, spend, assumptions, float(budget))
chosen = plan.loc[plan["selected"]]
policies = targeting.compare_policies(p, spend, assumptions)
optimal = policies.loc[policies["policy"] == "Expected profit > 0 (optimal)"].iloc[0]
cash = chosen["cash_cost"].sum()
profit = chosen["expected_profit"].sum()
saved = chosen["expected_saved_revenue"].sum()

theme.kpi_row(
    [
        theme.kpi("Customers to contact", f"{len(chosen):,}", f"of {len(frame):,} eligible"),
        theme.kpi("Cash spent", theme.gbp(cash), f"budget {theme.gbp(budget)}"),
        theme.kpi("Expected profit", theme.gbp(profit), f"ROI {profit / cash:.2f}" if cash else ""),
        theme.kpi("Revenue expected to be saved", theme.gbp(saved)),
    ]
)  # fmt: skip
if len(chosen) < optimal["contacted"]:
    theme.callout(
        f"The budget binds: {int(optimal['contacted']):,} customers are worth contacting for "
        f"{theme.gbp(optimal['expected_profit'])} in total, which needs "
        f"{theme.gbp(optimal['cash_cost'])}. Customers are taken in order of profit per pound."
    )
else:
    theme.callout(
        f"The budget does not bind: every one of the {len(chosen):,} profitable customers fits, "
        f"leaving {theme.gbp(budget - cash)} unspent. Spending more would lose money."
    )

left, right = st.columns([3, 2])
with left:
    economics = targeting.expected_profit(p, spend, assumptions)["expected_profit"].to_numpy()
    fig = go.Figure()
    for i, (name, order) in enumerate(
        (
            ("Ranked by expected profit", np.argsort(-economics, kind="stable")),
            ("Ranked by churn risk", np.argsort(-p, kind="stable")),
        )
    ):
        curve = targeting.profit_curve(economics, order)
        fig.add_scatter(
            x=curve["contacted"],
            y=curve["cumulative_profit"],
            name=name,
            line={"color": theme.CATEGORICAL[i], "width": 2},
        )
    fig.add_hline(y=0, line_color=theme.INK_SECONDARY, line_width=1)
    fig.add_vline(
        x=int(optimal["contacted"]),
        line_dash="dot",
        line_color=theme.INK_SECONDARY,
        annotation_text=f"optimum {int(optimal['contacted']):,}",
        annotation_position="top left",
    )
    fig.update_layout(
        title="Cumulative expected profit by customers contacted",
        height=380,
        yaxis_tickprefix="£",
        yaxis_tickformat="~s",
        xaxis_title="Customers contacted",
    )
    st.plotly_chart(fig, width="stretch")  # fmt: skip
with right:
    st.markdown("**Same customers, different rules**")
    st.dataframe(
        policies[["policy", "contacted", "expected_profit", "roi"]].round(
            {"expected_profit": 0, "roi": 2}),
        hide_index=True, width="stretch",
        column_config={
            "policy": "Rule", "contacted": st.column_config.NumberColumn("Contacts",
                                                                         format="localized"),
            "expected_profit": st.column_config.NumberColumn("Expected profit (£)",
                                                             format="localized"),
            "roi": "ROI",
        },
    )  # fmt: skip
    if len(chosen):
        mix = frame.loc[chosen.index].groupby("segment").size().sort_values(ascending=False)
        st.markdown("**Who is on the list**")
        st.dataframe(
            mix.rename("Customers").rename_axis("Segment").reset_index(),
            hide_index=True,
            width="stretch",
        )

st.subheader("Can the result be measured?")
baseline = float(1 - frame.loc[chosen.index, "p_churn"].mean()) if len(chosen) else 0.5
holdout = st.slider("Share held out as control", 0.05, 0.5, 0.2, 0.05, format="%.2f")
n_control = int(len(chosen) * holdout)
if n_control >= 20 and 0 < baseline < 1:
    detectable = experiments.minimum_detectable_uplift(
        baseline, n_control, ratio=(1 - holdout) / holdout
    )
    planned = save_rate * (1 - baseline)
    ok = detectable <= planned
    message = (
        f"With {n_control:,} customers held out, the test detects an uplift in purchase rate of "
        f"<b>{detectable:.1%}</b> or more (80% power); the planned effect is "
        f"<b>{planned:.1%}</b>. "
    )
    message += (
        "The list is large enough to measure the save rate."
        if ok
        else "The list is too small to measure it: widen the list, pool campaigns, or treat the "
        "result as directional."
    )
    theme.callout(message)
else:
    st.info("The list is too small for a holdout test.")

export = frame.loc[chosen.index, ["customer_id", "segment", "country", "risk_band", "p_churn",
                                  "expected_spend_if_active"]].assign(
    expected_profit=chosen["expected_profit"].round(2).to_numpy(),
    cash_cost=chosen["cash_cost"].round(2).to_numpy(),
    suggested_products=data.offers(frame.loc[chosen.index, "customer_id"]).to_numpy(),
)  # fmt: skip
st.download_button(
    "Download contact list (CSV)",
    export.to_csv(index=False).encode("utf-8"),
    file_name="retention_contact_list.csv",
    mime="text/csv",
    type="primary",
    disabled=export.empty,
)
