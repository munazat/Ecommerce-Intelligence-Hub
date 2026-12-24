"""Customer 360: one account's risk, value, the reasons behind the score and what to do."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hub.decision.targeting import CampaignAssumptions, break_even_save_rate, expected_profit
from hubui import data, theme

theme.header(
    "Customer 360",
    "One customer, the whole picture",
    "Churn risk, expected value, the drivers behind the score and the recommended action.",
)

scored = data.scored()
strategy = data.segment_strategy().set_index("segment")["action"]

with st.container(border=True):
    s, a, b, c = st.columns([2, 2, 2, 3])
    state = s.selectbox(
        "Customers",
        ["Active", "Lapsed", "All"],
        help="Active customers bought in the last 90 days and may be drifting away; lapsed "
        "customers have been silent longer and need a win-back offer.",
    )
    band = a.selectbox("Risk band", ["any", "high", "medium", "low"], index=1)
    order = b.selectbox("Sort by", ["Revenue at risk", "Expected 90-day revenue", "Churn risk"])
    pool = scored if state == "All" else scored.loc[scored["customer_state"] == state.lower()]
    pool = pool if band == "any" else pool.loc[pool["risk_band"] == band]
    if pool.empty:
        st.info("No customers match these filters.")
        st.stop()
    key = {
        "Revenue at risk": pool["p_churn"] * pool["expected_spend_if_active"],
        "Expected 90-day revenue": pool["expected_revenue_90d"],
        "Churn risk": pool["p_churn"],
    }[order]
    ids = pool.loc[key.sort_values(ascending=False).index, "customer_id"].tolist()
    customer_id = c.selectbox(
        "Customer",
        ids,
        format_func=lambda i: f"#{i}",
        help="Type to search by customer number.",
    )

row = scored.loc[scored["customer_id"] == customer_id].iloc[0]
assumptions = CampaignAssumptions()
is_lapsed = row.get("customer_state", "active") == "lapsed"
plan_rate = assumptions.lapsed_save_rate if is_lapsed else assumptions.save_rate
economics = expected_profit(
    [row["p_churn"]], [row["expected_spend_if_active"]], assumptions, [is_lapsed]
).iloc[0]
threshold = break_even_save_rate(row["p_churn"], row["expected_spend_if_active"], assumptions)

st.markdown(
    f"### Customer #{customer_id} &nbsp; {theme.badge(row['risk_band'])}",
    unsafe_allow_html=True,
)
st.caption(
    f"{row['segment']} · {row['country']} · first order {row['first_invoice_date']:%d %b %Y} · "
    f"last order {row['last_invoice_date']:%d %b %Y}"
)
if row["first_invoice_date"].date() == row["last_invoice_date"].date():
    gap_note = "every order so far on one day"
elif pd.notna(row["overdue_ratio"]):
    gap_note = f"{row['overdue_ratio']:.1f}x their usual gap between orders"
else:
    gap_note = "single order so far"
refunded = row["gross_revenue"] - row["net_revenue"]
spend_note = f"{int(row['frequency'])} orders"
if row["gross_revenue"] > 0 and refunded / row["gross_revenue"] >= 0.2:
    spend_note += f"; {theme.gbp(refunded)} of {theme.gbp(row['gross_revenue'])} refunded"
theme.kpi_row(
    [
        theme.kpi("Churn risk, 90 days", f"{row['p_churn']:.0%}", "chance of no order in 90 days"),
        theme.kpi("Expected revenue, 90 days", theme.gbp(row["expected_revenue_90d"]),
                  f"{theme.gbp(row['expected_spend_if_active'])} if they buy"),
        theme.kpi("Lifetime spend, net", theme.gbp(row["net_revenue"]), spend_note),
        theme.kpi("Days since last order", f"{int(row['recency_days'])}", gap_note),
    ]
)  # fmt: skip

st.write("")
why, act = st.columns([3, 2])
with why:
    st.subheader("Why this score")
    if is_lapsed:
        st.markdown(
            f"No order for **{int(row['recency_days'])} days**. The churn model only learned "
            "from customers who bought in the last 90 days, so it is not used here. The risk "
            "comes from a buying-rhythm model, which compares this silence with the customer's "
            "own pace: "
            f"{int(row['frequency'])} orders over {int(row['tenure_days'])} days. On held-out "
            "months it matched the churn actually observed among lapsed customers far more "
            "closely. The drivers below show what the churn model would have said."
        )
    explanation = data.bundle().explain(scored.loc[[row.name]], n=4)[0]
    drivers = explanation["raises_risk"][:4] + explanation["lowers_risk"][:4]
    drivers = sorted(drivers, key=lambda d: d["contribution"])
    fig = go.Figure(
        go.Bar(
            x=[d["contribution"] for d in drivers],
            y=[d["sentence"].split(" (")[0] for d in drivers],
            orientation="h",
            marker={"color": [theme.STATUS["high"] if d["contribution"] > 0
                              else theme.CATEGORICAL[0] for d in drivers]},
            customdata=[d["sentence"] for d in drivers],
            hovertemplate="%{customdata}<extra></extra>",
        )
    )  # fmt: skip
    fig.update_layout(
        height=320,
        xaxis_title="Push on churn risk (log-odds; right raises risk)",
        hovermode="closest",
        margin={"l": 10, "r": 10, "t": 10, "b": 40},
    )
    fig.add_vline(x=0, line_color=theme.INK_SECONDARY, line_width=1)
    st.plotly_chart(fig, width="stretch")
    for sentence in explanation["summary"]:
        st.markdown(f"- {sentence}")
with act:
    st.subheader("Recommended action")
    contact = economics["expected_profit"] > 0
    verdict = "Contact" if contact else "Do not contact"
    theme.callout(
        f"<b>{verdict}.</b> Expected campaign profit for this customer is "
        f"<b>{theme.gbp(economics['expected_profit'], pence=True)}</b> under the default "
        f"assumptions ({plan_rate:.0%} save rate for {'lapsed' if is_lapsed else 'active'} "
        f"customers, {assumptions.discount:.0%} voucher, £{assumptions.contact_cost:.0f} "
        "contact)."
    )
    if threshold == float("inf"):
        st.markdown("Contacting this customer cannot pay back at any save rate.")
    else:
        st.markdown(
            f"Worth a contact if more than **{min(threshold, 1):.1%}** of customers like this "
            "can be won back."
        )
    st.markdown(f"**Segment play** · {strategy.get(row['segment'], 'n/a')}")
    recs = data.recommendations()
    picks = recs.loc[recs["customer_id"] == customer_id].sort_values("rank")
    if len(picks):
        st.markdown("**What to offer** · bought by similar customers, not yet by this one")
        st.markdown("\n".join(f"{r.rank}. {r.description}" for r in picks.itertuples()))
    if row["frequency"] > 1:
        alive = f"{row['p_alive']:.0%} chance they are still a customer, "
    else:
        # BG/NBD cannot tell a one-time buyer who left from one who is still around: with no
        # repeat purchase it reports 100% alive by construction, so the number is withheld.
        alive = "one order so far, so whether they are still a customer cannot be told yet; "
    st.markdown(
        f"**Buying rhythm** · {alive}{row['expected_purchases_90d']:.2f} expected orders in "
        "90 days."
    )

st.subheader("Order history")
orders = data.customer_orders()
history = orders.loc[orders["customer_id"] == customer_id]
fig = go.Figure()
for reversal, name, color in (
    (False, "Order", theme.CATEGORICAL[0]),
    (True, "Return / cancellation", theme.STATUS["high"]),
):
    part = history.loc[history["is_reversal"] == reversal]
    if len(part):
        fig.add_scatter(
            x=part["invoice_date"],
            y=part["net_revenue"],
            name=name,
            mode="markers",
            marker={"color": color, "size": 9, "line": {"color": "#ffffff", "width": 1.5}},
            hovertemplate="%{x|%d %b %Y}: £%{y:,.2f}<extra>" + name + "</extra>",
        )
fig.add_vline(x=row["snapshot_date"], line_dash="dot", line_color=theme.INK_SECONDARY)
fig.add_hline(y=0, line_color=theme.GRID, line_width=1)
fig.update_layout(
    height=320, yaxis_tickprefix="£", hovermode="closest", title="Each order and return"
)
st.plotly_chart(fig, width="stretch")  # fmt: skip
st.caption("Dotted line: scoring date. Orders after it are what the model was trying to predict.")
