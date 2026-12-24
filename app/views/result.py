"""Read my result: what did the campaign really earn? Contacted against held-out customers."""

from __future__ import annotations

import io
import logging

import numpy as np
import pandas as pd
import streamlit as st

from hub.decision import holdout
from hub.onboarding import infer_mapping, load_orders, missing_fields, standardise
from hub.reporting.insights import CURRENCY_PREFIX, money
from hubui import data, theme

LOGGER = logging.getLogger("hub.app.result")

theme.header(
    "Your data",
    "Read my result",
    "A month after a campaign, upload the contact list you downloaded (it says who was "
    "contacted and who was held out) and a fresh order export. Because chance decided who was "
    "held out, the difference between the two groups is what the campaign caused.",
)


def fail(message: str, error: Exception | None = None) -> None:
    if error is not None:
        LOGGER.warning("result failed: %s", error, exc_info=error)
    st.error(message)
    st.stop()


@st.cache_data(show_spinner=False, max_entries=4)
def read_list(payload: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(payload), dtype=str, encoding="utf-8-sig")


@st.cache_data(show_spinner=False, max_entries=4)
def read_later(payload: bytes):
    raw = load_orders(payload)
    mapping = infer_mapping(raw.columns, strict=False)
    if missing_fields(mapping):
        return None, missing_fields(mapping)
    return holdout.later_orders_from(standardise(raw, mapping)), None


@st.cache_data(show_spinner=False)
def simulated_example() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A made-up test on the sample store's customers, to show how the page reads one."""
    sample = standardise(load_orders(data.SAMPLE_DIR / "shopify_orders_sample.csv"))
    keys = sample.customer_keys.reset_index(drop=True)
    customers = pd.DataFrame({"customer_key": keys, "customer_state": "active"})
    plan = holdout.assign_groups(customers, hold_out_share=0.5, test_id=20240301,
                                 list_date="2024-03-01")  # fmt: skip
    rng = np.random.default_rng(7)
    rate = np.where(plan["group"] == holdout.CONTACT, 0.34, 0.18)
    bought = plan.loc[rng.random(len(plan)) < rate, "customer_key"]
    later = pd.DataFrame({
        "customer_key": bought.to_numpy(),
        "invoice_date": pd.Timestamp("2024-03-01") + pd.to_timedelta(
            rng.integers(0, 30, len(bought)), unit="D"),
        "order_value": rng.gamma(2.0, 150.0, len(bought)).round(2),
    })  # fmt: skip
    return plan, later


with st.container(border=True):
    left, right = st.columns(2)
    list_file = left.file_uploader("Contact list (the CSV you downloaded)", type=["csv"])
    later_file = right.file_uploader("Order export from after the campaign",
                                     type=["csv", "txt", "xlsx", "xls"])  # fmt: skip
    example = st.toggle("Show a simulated example instead", value=False)

if example:
    plan, later = simulated_example()
    st.info(
        "Simulated data: the customers are the sample store's, but who bought afterwards is "
        "made up. It shows how a test is read, not a real result."
    )
elif list_file is None or later_file is None:
    st.info("Upload both files, or switch on the simulated example.")
    st.stop()
else:
    try:
        plan = read_list(list_file.getvalue())
    except Exception as error:  # noqa: BLE001
        fail("We could not read the contact list. Upload the CSV exactly as downloaded.", error)
    if "group" not in plan:
        fail("This list has no 'group' column, so it was not set up as a test. Lists downloaded "
             "from Analyse your store or the Campaign optimizer have one.")  # fmt: skip
    try:
        later, missing = read_later(later_file.getvalue())
    except Exception as error:  # noqa: BLE001
        fail("We could not read the order export as CSV or Excel.", error)
    if later is None:
        fail("The order export is missing: " + ", ".join(missing) + ". Use the same kind of "
             "export as before (for Shopify: Orders > Export > All orders).")  # fmt: skip

list_date = pd.to_datetime(plan.get("list_date"), errors="coerce").min()
with st.container(border=True):
    a, b, c, d = st.columns(4)
    start = a.date_input(
        "Campaign start",
        value=(list_date if pd.notna(list_date) else later["invoice_date"].min()).date(),
    )
    window = b.number_input("Days to count", 7, 120, holdout.DEFAULT_WINDOW_DAYS, 1)
    margin = c.slider("Gross margin", 0.10, 0.80, 0.40, 0.05, format="%.2f")
    contact_cost = d.number_input("Cost per contact", 0.0, value=0.5, step=0.5)
    voucher = a.slider("Voucher value (used when the export has no discount amounts)",
                       0.0, 0.40, 0.10, 0.01, format="%.2f")  # fmt: skip
    currency = b.selectbox("Currency", list(CURRENCY_PREFIX), index=0)

try:
    result = holdout.read_result(
        plan, later, margin=margin, contact_cost=contact_cost, voucher_value=voucher,
        window_days=int(window), start=pd.Timestamp(start),
    )  # fmt: skip
except ValueError as error:
    fail(str(error))


def cash(value: float) -> str:
    return money(value, currency)


low, high = result.extra_profit_ci
st.subheader({"made money": "The campaign made money", "lost money": "The campaign lost money",
              "not clear yet": "Not clear yet"}[result.verdict])  # fmt: skip
theme.kpi_row(
    [
        theme.kpi("Extra orders", f"{result.extra_orders:,.0f}",
                  f"{result.extra_buy_rate:+.1%} more customers bought"),
        theme.kpi("Extra revenue", cash(result.extra_revenue), "before discounts"),
        theme.kpi("Extra profit", cash(result.extra_profit),
                  f"95% range {cash(low)} to {cash(high)}"),
        theme.kpi("Could it be luck?", f"{result.p_value:.0%}",
                  "chance of a gap this big with no real effect"),
    ]
)  # fmt: skip
for line in holdout.explain(result, cash):
    st.markdown(f"- {line}")

rows = []
for name, outcome in (("Contacted", result.contact), ("Held out", result.hold_out)):
    rows.append({
        "Group": name, "Customers": outcome.customers, "Bought": outcome.buyers,
        "Buy rate": outcome.buy_rate, "Orders": outcome.orders,
        "Revenue per customer": outcome.revenue_per_customer,
        "Discounts": outcome.discounts,
    })  # fmt: skip
st.dataframe(
    pd.DataFrame(rows), hide_index=True, width="stretch",
    column_config={"Buy rate": st.column_config.NumberColumn(format="percent"),
                   "Revenue per customer": st.column_config.NumberColumn(format="localized"),
                   "Discounts": st.column_config.NumberColumn(format="localized")},
)  # fmt: skip
st.caption(
    "Extra profit = gross margin on the extra revenue, less discounts given to contacted "
    "customers and the cost of each contact. The range is a 95% confidence interval."
)
