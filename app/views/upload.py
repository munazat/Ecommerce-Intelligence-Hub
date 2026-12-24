"""Analyse your store: upload an order export, confirm what was read, get a brief and a list."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from hub.decision import discounts, holdout
from hub.decision.targeting import CampaignAssumptions
from hub.exports import to_safe_csv
from hub.onboarding import LOSS_LIMIT, infer_mapping, load_orders, missing_fields, standardise
from hub.reporting.build import build_client_report
from hub.reporting.insights import CURRENCY_PREFIX, money
from hubui import data, theme

LOGGER = logging.getLogger("hub.app.upload")

theme.header(
    "Your data",
    "Analyse your store",
    "Upload an order export from Shopify, WooCommerce or any CSV or Excel file with an order "
    "id, date, customer, quantity and price. The file is processed in memory and never written "
    "to disk; the last few results stay in this server's memory to keep the page quick, until "
    "the app restarts. To share nothing personal, replace emails with codes before uploading.",
)

samples = {
    "Sample Shopify export (195 customers)": data.SAMPLE_DIR / "shopify_orders_sample.csv",
    "Sample retailer CSV (195 customers)": data.SAMPLE_DIR / "online_retail_ii_sample.csv",
}
with st.container(border=True):
    left, right = st.columns([3, 2])
    upload = left.file_uploader("Order export (CSV or Excel)", type=["csv", "txt", "xlsx", "xls"])
    sample = right.selectbox("…or try a sample", ["", *samples], format_func=lambda s: s or "—")
    name = right.text_input("Store name for the report", "Your store", max_chars=80)

if upload is None and not sample:
    st.info("Upload a file or pick a sample to begin.")
    st.stop()

raw_bytes = upload.getvalue() if upload is not None else samples[sample].read_bytes()

FIELD_LABELS = {
    "invoice_no": "Order id *",
    "invoice_date": "Order date *",
    "customer_id": "Customer id or email *",
    "quantity": "Quantity *",
    "unit_price": "Unit price (or line total) *",
    "revenue": "Line total (or unit price) *",
    "line_discount": "Line discount",
    "discount_code": "Discount code",
    "discount_amount": "Order discount amount",
    "status": "Order or payment status",
    "refunded_amount": "Refunded amount",
    "phone": "Phone (when there is no email)",
    "currency": "Currency",
    "stock_code": "Product / SKU",
    "description": "Product name",
    "country": "Country",
}


def fail(message: str, error: Exception | None = None) -> None:
    """Stop with a plain message; never show a traceback to a store owner."""
    if error is not None:
        LOGGER.warning("upload failed: %s", error, exc_info=error)
    st.error(message)
    st.stop()


@st.cache_data(show_spinner=False, max_entries=4)
def read_file(payload: bytes):
    return load_orders(payload)


@st.cache_data(show_spinner=False, max_entries=4)
def read_standard(payload: bytes, mapping_items, dayfirst, currency):
    return standardise(read_file(payload), dict(mapping_items), dayfirst=dayfirst,
                       currency=currency)  # fmt: skip


@st.cache_data(show_spinner=False, max_entries=4)
def run(payload: bytes, store: str, mapping_items, dayfirst, currency, settings):  # noqa: PLR0917
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "brief.pdf"
        _, analysis = build_client_report(
            payload, store, output, dict(mapping_items), dayfirst=dayfirst, currency=currency,
            assumptions=CampaignAssumptions(**dict(settings)),
        )  # fmt: skip
        return output.read_bytes(), analysis


try:
    raw = read_file(raw_bytes)
except Exception as error:  # noqa: BLE001 - any unreadable file gets the same plain answer
    fail("We could not read this file as CSV or Excel. Export it again as CSV (UTF-8).", error)
columns = [str(column) for column in raw.columns]

# ---- 1. Columns ------------------------------------------------------------------------
detected = infer_mapping(columns, strict=False)
incomplete = bool(missing_fields(detected))
with st.expander(
    "Columns: fix the mapping below" if incomplete else "Columns we matched (adjust if needed)",
    expanded=incomplete,
):
    if incomplete:
        st.warning("Some required columns were not recognised. Pick them from your file.")
    mapping: dict[str, str] = {}
    grid = st.columns(2)
    options = ["—", *columns]
    for i, (field, label) in enumerate(FIELD_LABELS.items()):
        current = detected.get(field)
        choice = grid[i % 2].selectbox(
            label,
            options,
            index=options.index(current) if current in options else 0,
            key=f"map_{field}",
        )
        if choice != "—":
            mapping[field] = choice
    if "unit_price" in mapping and "revenue" in mapping:
        st.caption("Line revenue is computed as quantity x unit price; the total is ignored.")

missing = missing_fields(mapping)
if missing:
    st.info("Still needed: " + ", ".join(missing) + ".")
    st.stop()
mapping_items = tuple(sorted(mapping.items()))

# ---- 2. Does this match your shop? ------------------------------------------------------
date_choice = st.session_state.get("date_order", "Detect automatically")
dayfirst = {"Detect automatically": None, "Day first (25/12/2024)": True,
            "Month first (12/25/2024)": False}[date_choice]  # fmt: skip
currency_choice = st.session_state.get("currency_choice", "Detect automatically")
currency = None if currency_choice == "Detect automatically" else currency_choice
try:
    standard = read_standard(raw_bytes, mapping_items, dayfirst, currency)
    check = standard.check
except Exception as error:  # noqa: BLE001
    fail("We could not read orders from this file with that column mapping. Check the columns "
         "chosen above, especially the date, quantity and price.", error)  # fmt: skip

shown_currency = check.currency or "GBP"
st.subheader("Does this match your shop?")
st.caption("Check these against your own sales report before reading any result.")
period = (
    f"{check.first_order:%d %b %Y} to {check.last_order:%d %b %Y}" if check.first_order else "—"
)
theme.kpi_row(
    [
        theme.kpi("Orders", f"{check.orders:,}", period),
        theme.kpi("Customers who bought", f"{check.customers:,}"),
        theme.kpi("Sales before refunds", money(check.gross_revenue, shown_currency),
                  f"refunds {money(check.refunds, shown_currency)}"),
        theme.kpi("Rows used", f"{check.rows_used:,} of {check.rows_read:,}",
                  f"{check.lost_share:.1%} skipped" if check.rows_skipped else "none skipped"),
    ]
)  # fmt: skip
details = [
    f"Line revenue from **{check.revenue_basis}**.",
    f"Dates read as **{check.date_order}**.",
    f"Currency: **{check.currency or 'not stated (assumed GBP)'}**.",
]
if standard.has_discounts:
    taken = float(standard.orders["discount_amount"].sum())
    details.append(f"Discounts of **{money(taken, shown_currency)}** were taken off sales.")
if check.skipped:
    reasons = "; ".join(f"{reason} ({count:,})" for reason, count in check.skipped.items())
    details.append(f"Rows skipped: {reasons}.")
st.markdown(" ".join(details))
for warning in check.warnings:
    st.warning(warning)

with st.expander("Something looks wrong? Change how dates and money are read"):
    a, b = st.columns(2)
    a.selectbox(
        "Date order",
        ["Detect automatically", "Day first (25/12/2024)", "Month first (12/25/2024)"],
        key="date_order",
    )
    b.selectbox("Currency", ["Detect automatically", *CURRENCY_PREFIX], key="currency_choice")

if not check.acceptable:
    fail(
        f"{check.lost_share:.0%} of rows could not be used (the limit is {LOSS_LIMIT:.0%}), so "
        "the results would not describe your shop. Check the column mapping above, or the "
        "reasons listed, and upload again."
    )
if not st.checkbox("These totals match my shop. Show the analysis.", key="confirmed"):
    st.stop()

# ---- 3. Your economics ------------------------------------------------------------------
default_cost = 3.0 if shown_currency in ("GBP", "USD", "EUR", "AUD", "CAD", "NZD") else 0.0
with st.expander("Your campaign economics", expanded=True):
    st.caption(
        "Profit depends on these. The save rate is a guess until a test measures it, so the "
        "results show 5%, 10% and 15% side by side and the rate at which the list breaks even."
    )
    a, b, c = st.columns(3)
    margin = a.slider("Gross margin", 0.10, 0.80, 0.40, 0.05, format="%.2f")
    discount = b.slider("Voucher value", 0.0, 0.40, 0.10, 0.01, format="%.2f")
    contact_cost = c.number_input(
        f"Cost per contact ({shown_currency})", min_value=0.0, value=default_cost, step=0.5
    )
    a, b, c = st.columns(3)
    save_rate = a.slider("Save rate, active customers", 0.01, 0.40, 0.15, 0.01, format="%.2f")
    lapsed_rate = b.slider("Save rate, lapsed customers", 0.0, 0.40, 0.05, 0.01, format="%.2f")
    redemption = c.slider("Voucher use by customers who would buy anyway", 0.0, 1.0, 0.30, 0.05,
                          format="%.2f")  # fmt: skip
    hold_out_share = a.slider(
        "Hold-out share", 0.10, 0.50, holdout.DEFAULT_HOLD_OUT_SHARE, 0.05, format="%.2f",
        help="This share of the list, picked at random, is not contacted. Comparing them with "
        "the contacted customers later shows what the campaign really earned.",
    )  # fmt: skip
if discount >= margin:
    fail("The voucher is worth more than the margin, so every save would lose money.")
settings = (
    ("margin", margin), ("discount", discount), ("contact_cost", float(contact_cost)),
    ("save_rate", save_rate), ("redemption_rate", redemption), ("lapsed_save_rate", lapsed_rate),
)  # fmt: skip

try:
    with st.spinner("Scoring customers and writing the brief…"):
        pdf, analysis = run(raw_bytes, name, mapping_items, dayfirst, currency, settings)
except Exception as error:  # noqa: BLE001
    fail("We could not analyse this file. If it is a standard Shopify or WooCommerce export, "
         "please send it to us and we will fix the reader.", error)  # fmt: skip

customers, kpis = analysis.customers, analysis.kpis
cur = kpis["currency"]
scenarios = analysis.scenarios.set_index("customers")
every = scenarios.loc["all"]
break_even = every["break_even_save_rate"]

# ---- 4. Results -------------------------------------------------------------------------
st.subheader("What it means")
theme.kpi_row(
    [
        theme.kpi("Net revenue", money(kpis["net_revenue"], cur), f"{kpis['orders']:,} orders"),
        theme.kpi("Expected revenue, 90 days", money(kpis["expected_revenue_90d"], cur),
                  "existing customers"),
        theme.kpi("Customers to contact", f"{int(every['planned_contacts']):,}",
                  f"{kpis['contacts_by_state'].get('active', 0):,} active · "
                  f"{kpis['contacts_by_state'].get('lapsed', 0):,} lapsed"),
        theme.kpi("List breaks even at",
                  f"{break_even:.1%}" if np.isfinite(break_even) else "never",
                  "of at-risk customers saved"),
    ]
)  # fmt: skip
for warning in analysis.warnings:
    st.warning(warning)

st.markdown("**Profit from the planned list if this share of at-risk customers comes back**")
table = scenarios.reset_index()
table["customers"] = table["customers"].str.capitalize()
table["break_even"] = table["break_even_save_rate"].map(
    lambda v: f"{v:.1%}" if np.isfinite(v) else "never"
)
for rate in ("5%", "10%", "15%"):
    table[rate] = table[f"planned_list_profit_at_{rate}"].map(lambda v: money(v, cur))
st.dataframe(
    table[["customers", "scored", "planned_contacts", "break_even", "5%", "10%", "15%"]],
    hide_index=True, width="stretch",
    column_config={"customers": "Customers", "scored": "Scored",
                   "planned_contacts": "Planned list", "break_even": "Breaks even at"},
)  # fmt: skip

left, right = st.columns([3, 2])
with left:
    by_band = customers.groupby("risk_band").size().reindex(["low", "medium", "high"]).fillna(0)
    fig = go.Figure(
        go.Bar(
            x=[f"{theme.STATUS_ICON[b]} {b}" for b in by_band.index], y=by_band.values,
            marker_color=[theme.STATUS[b] for b in by_band.index],
            text=by_band.astype(int).values, textposition="outside",
        )
    )  # fmt: skip
    fig.update_layout(title="Customers by churn risk", height=320, hovermode="closest")
    st.plotly_chart(fig, width="stretch")
with right:
    safe_name = "".join(ch for ch in name if ch.isalnum() or ch in " -_").strip()
    st.download_button(
        "Download the executive brief (PDF)",
        pdf,
        file_name=f"{safe_name.replace(' ', '_') or 'store'}_customer_brief.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
    )
    contacts = customers.loc[customers["contact"]]
    key = "customer_key" if "customer_key" in contacts else "customer_id"
    test_id = st.session_state.setdefault("test_id", holdout.new_test_id())
    export = holdout.assign_groups(
        contacts[[key, "customer_state", "segment", "risk_band", "p_churn",
                  "expected_revenue_90d", "expected_profit"]],
        hold_out_share=hold_out_share, test_id=test_id,
    ).sort_values(["group", "expected_profit"], ascending=[True, False])  # fmt: skip
    held = int((export["group"] == holdout.HOLD_OUT).sum())
    st.download_button(
        "Download the contact list (CSV)",
        to_safe_csv(export),
        file_name=f"contact_list_test_{test_id}.csv", mime="text/csv", width="stretch",
    )  # fmt: skip
    st.caption(
        f"Contact only the {len(export) - held:,} rows marked **contact**; leave the {held:,} "
        "marked **hold out** alone. Keep the file: in a month, upload it with a fresh order "
        "export on **Read my result** to see what the campaign earned."
    )
    st.caption(
        "Values come from models fitted on your own orders. Churn risk for active customers "
        "uses a model trained on the reference retailer; see the brief's method note."
    )

st.subheader("Highest-value customers at risk")
view = customers.assign(at_risk=customers["p_churn"] * customers["expected_spend_if_active"])
key = "customer_key" if "customer_key" in view else "customer_id"
st.dataframe(
    view.nlargest(25, "at_risk")[[key, "customer_state", "segment", "p_churn", "recency_days",
                                  "frequency", "net_revenue", "at_risk"]].round(2),
    hide_index=True, width="stretch",
    column_config={key: "Customer", "customer_state": "Customers", "segment": "Segment",
                   "recency_days": "Days since last order", "frequency": "Orders",
                   "p_churn": st.column_config.NumberColumn("Churn risk", format="percent"),
                   "net_revenue": st.column_config.NumberColumn(f"Net spend ({cur})",
                                                                format="localized"),
                   "at_risk": st.column_config.NumberColumn(f"Revenue at risk ({cur})",
                                                            format="localized")},
)  # fmt: skip

# ---- 5. Discount Leak Check ----------------------------------------------------------------
st.subheader("Discount Leak Check")
leak = discounts.leak_check(standard.orders) if standard.has_discounts else None
if leak is None:
    st.caption(
        "Your file does not say which orders used a discount. Shopify exports include Discount "
        "Code and Discount Amount; map them above to see where your discounts went."
    )
else:
    theme.kpi_row(
        [
            theme.kpi("Discounts given", money(leak.discount_total, cur),
                      f"{leak.discount_rate:.1%} of prices"),
            theme.kpi("Orders with a discount", f"{leak.discounted_share:.0%}",
                      f"{leak.discounted_orders:,} of {leak.orders:,}"),
            theme.kpi("To customers already buying", money(leak.leak, cur),
                      f"{leak.leak_share:.0%} of discounts"),
            theme.kpi("…who had paid full price before", money(leak.leak_full_price_buyers, cur)),
        ]
    )  # fmt: skip
    if upload is None:
        st.info("The orders in this sample are real; its discount codes are simulated, so the "
                "check has something to show.")  # fmt: skip
    st.markdown(" ".join(discounts.summary(leak, lambda v: money(v, cur))))
    left, right = st.columns(2)
    groups = leak.by_group.reset_index()
    groups["group"] = groups["group"].str.capitalize()
    left.dataframe(
        groups[["group", "orders", "discount", "share_of_discount"]],
        hide_index=True, width="stretch",
        column_config={"group": "Who got it", "orders": "Orders",
                       "discount": st.column_config.NumberColumn(f"Discount ({cur})",
                                                                 format="localized"),
                       "share_of_discount": st.column_config.NumberColumn("Share",
                                                                          format="percent")},
    )  # fmt: skip
    right.dataframe(
        leak.by_code.head(10).reset_index(),
        hide_index=True, width="stretch",
        column_config={"code": "Code", "orders": "Orders",
                       "discount": st.column_config.NumberColumn(f"Discount ({cur})",
                                                                 format="localized"),
                       "already_buying_share": st.column_config.NumberColumn(
                           "To customers already buying", format="percent"),
                       "first_order_share": st.column_config.NumberColumn(
                           "First orders", format="percent")},
    )  # fmt: skip
    st.caption(
        f"An order counts as 'already buying' when the same customer had ordered in the "
        f"previous {leak.active_days} days."
    )
