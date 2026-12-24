"""Campaign optimizer: a budget in, a list of customers and an expected return out."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from hub.decision import experiments, holdout, targeting
from hub.exports import to_safe_csv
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
        "Save rate, active customers",
        0.01,
        0.40,
        0.15,
        0.01,
        format="%.2f",
        help="Share of would-be churners the contact wins back, among customers who bought in "
        "the last 90 days. An assumption until a randomised holdout measures it.",
    )
    lapsed_save_rate = st.slider(
        "Save rate, lapsed customers",
        0.0,
        0.40,
        0.05,
        0.01,
        format="%.2f",
        help="The same for customers silent more than 90 days. Winning back someone who has "
        "already gone is harder, so the planning default is a third of the active rate.",
    )
    redemption = st.slider("Voucher use by non-churners", 0.0, 1.0, 0.30, 0.05, format="%.2f")

if discount >= margin:
    st.error("The voucher is worth more than the margin, so every save loses money.")
    st.stop()
assumptions = targeting.CampaignAssumptions(
    margin, discount, contact_cost, save_rate, redemption, lapsed_save_rate
)

with st.container(border=True):
    a, d, b, c = st.columns([2, 2, 3, 3])
    budget = a.number_input("Budget (£)", min_value=0, value=5_000, step=500)
    state = d.selectbox(
        "Customers",
        ["All", "Active (bought in 90 days)", "Lapsed (silent longer)"],
        help="Active and lapsed customers need different campaigns: a retention nudge for one, "
        "a win-back offer for the other. Plan them separately.",
    )
    segments = b.multiselect("Segments", theme.SEGMENT_ORDER, placeholder="All segments")
    countries = c.multiselect("Countries", data.countries(), placeholder="All countries")
frame = scored
if state != "All":
    frame = frame.loc[frame["customer_state"] == ("active" if state.startswith("Active")
                                                  else "lapsed")]  # fmt: skip
if segments:
    frame = frame.loc[frame["segment"].isin(segments)]
if countries:
    frame = frame.loc[frame["country"].isin(countries)]
frame = frame.reset_index(drop=True)
if frame.empty:
    st.warning("No customers match these filters.")
    st.stop()

p, spend = frame["p_churn"].to_numpy(), frame["expected_spend_if_active"].to_numpy()
lapsed = (frame["customer_state"] == "lapsed").to_numpy()
plan = targeting.allocate_budget(p, spend, assumptions, float(budget), lapsed)
chosen = plan.loc[plan["selected"]]
policies = targeting.compare_policies(p, spend, assumptions, lapsed)
optimal = policies.loc[policies["policy"] == "Expected profit > 0 (optimal)"].iloc[0]
cash = chosen["cash_cost"].sum()
profit = chosen["expected_profit"].sum()
saved = chosen["expected_saved_revenue"].sum()

theme.kpi_row(
    [
        theme.kpi("Customers to contact", f"{len(chosen):,}",
                  f"{int((~lapsed[chosen.index]).sum()):,} active · "
                  f"{int(lapsed[chosen.index].sum()):,} lapsed"),
        theme.kpi("Cash spent", theme.gbp(cash), f"budget {theme.gbp(budget)}"),
        theme.kpi("Expected profit", theme.gbp(profit),
                  f"£{profit / cash:.2f} profit per £1 spent" if cash else ""),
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
    economics = targeting.expected_profit(p, spend, assumptions, lapsed)[
        "expected_profit"
    ].to_numpy()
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
        annotation_position="bottom right",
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
            "roi": "Profit per £1",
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

st.subheader("What if the save rate is different?")
st.caption(
    "The save rate is the one number no history can supply. Each column re-plans the list as if "
    "that share of at-risk customers came back; the break-even is the save rate at which the "
    "list planned above stops making money."
)
scenarios = targeting.save_rate_scenarios(frame, assumptions)
table = scenarios.assign(
    customers=scenarios["customers"].str.capitalize(),
    break_even_save_rate=scenarios["break_even_save_rate"].map(
        lambda v: f"{v:.1%}" if np.isfinite(v) else "never"
    ),
)
st.dataframe(
    table[["customers", "planned_contacts", "break_even_save_rate", "profit_at_5%",
           "profit_at_10%", "profit_at_15%"]].round(0),
    hide_index=True, width="stretch",
    column_config={
        "customers": "Customers",
        "planned_contacts": st.column_config.NumberColumn("Planned list", format="localized"),
        "break_even_save_rate": "List breaks even at",
        "profit_at_5%": st.column_config.NumberColumn("Profit if 5% return (£)",
                                                      format="localized"),
        "profit_at_10%": st.column_config.NumberColumn("If 10% (£)", format="localized"),
        "profit_at_15%": st.column_config.NumberColumn("If 15% (£)", format="localized"),
    },
)  # fmt: skip

st.subheader("Can the result be measured?")
baseline = float(1 - frame.loc[chosen.index, "p_churn"].mean()) if len(chosen) else 0.5
hold_out_share = st.slider("Share held out as control", 0.05, 0.5, 0.2, 0.05, format="%.2f")
n_control = int(len(chosen) * hold_out_share)
if n_control >= 20 and 0 < baseline < 1:
    detectable = experiments.minimum_detectable_uplift(
        baseline, n_control, ratio=(1 - hold_out_share) / hold_out_share
    )
    rates = targeting.save_rates(len(frame), assumptions, lapsed)
    planned = float((rates[chosen.index] * p[chosen.index]).mean())
    ok = detectable <= planned
    message = (
        f"With {n_control:,} customers held out, the test can reliably spot a rise in the share "
        f"who buy of <b>{detectable:.1%}</b> or more (8 times in 10); the plan expects "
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

export = frame.loc[chosen.index, ["customer_id", "customer_state", "segment", "country",
                                  "risk_band", "p_churn", "expected_spend_if_active"]].assign(
    expected_profit=chosen["expected_profit"].round(2).to_numpy(),
    cash_cost=chosen["cash_cost"].round(2).to_numpy(),
    suggested_products=data.offers(frame.loc[chosen.index, "customer_id"]).to_numpy(),
)  # fmt: skip
test_id = st.session_state.setdefault("test_id", holdout.new_test_id())
if not export.empty:
    export = holdout.assign_groups(export, hold_out_share=hold_out_share, test_id=test_id)
    st.caption(
        f"The list marks {int((export['group'] == holdout.HOLD_OUT).sum()):,} customers, picked "
        "at random, as **hold out**: do not contact them. Upload the list with a later order "
        "export on **Read my result** to see what the campaign earned."
    )
st.download_button(
    "Download contact list (CSV)",
    to_safe_csv(export),
    file_name=f"retention_contact_list_test_{test_id}.csv",
    mime="text/csv",
    type="primary",
    disabled=export.empty,
)
