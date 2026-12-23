"""Analyse your store: upload an order export, get scored customers and a PDF brief."""

from __future__ import annotations

import tempfile
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from hub.onboarding import infer_mapping, load_orders
from hub.reporting.build import build_client_report
from hubui import data, theme

theme.header(
    "Your data",
    "Analyse your store in a minute",
    "Upload an order export from Shopify, WooCommerce or any CSV with an order id, date, "
    "customer, quantity and price. Nothing is stored; the file is processed in memory.",
)

samples = {
    "Sample Shopify export (200 customers)": data.SAMPLE_DIR / "shopify_orders_sample.csv",
    "Sample retailer CSV (200 customers)": data.SAMPLE_DIR / "online_retail_ii_sample.csv",
}
with st.container(border=True):
    left, right = st.columns([3, 2])
    upload = left.file_uploader("Order export (CSV or Excel)", type=["csv", "xlsx", "xls"])
    sample = right.selectbox("…or try a sample", ["", *samples], format_func=lambda s: s or "—")
    name = right.text_input("Store name for the report", "Your store")

if upload is None and not sample:
    st.info("Upload a file or pick a sample to begin.")
    st.stop()

raw_bytes = upload.getvalue() if upload is not None else samples[sample].read_bytes()


@st.cache_data(show_spinner=False, max_entries=4)
def run(payload: bytes, store: str):
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "brief.pdf"
        _, analysis = build_client_report(payload, store, output)
        return output.read_bytes(), analysis.customers, analysis.kpis, analysis.warnings


try:
    columns = list(load_orders(raw_bytes).columns)
    mapping = infer_mapping(columns)
    with st.expander("Column mapping we detected"):
        st.json(mapping)
    with st.spinner("Scoring customers and writing the brief…"):
        pdf, customers, kpis, warnings = run(raw_bytes, name)
except (ValueError, KeyError) as error:
    st.error(f"We could not read this file: {error}")
    st.stop()

theme.kpi_row(
    [
        theme.kpi("Net revenue", theme.gbp(kpis["net_revenue"]),
                  f"{kpis['orders']:,} orders"),
        theme.kpi("Repeat purchase rate", f"{kpis['repeat_purchase_rate']:.1%}"),
        theme.kpi("Expected revenue, 90 days", theme.gbp(kpis["expected_revenue_90d"])),
        theme.kpi("Customers to contact", f"{kpis['recommended_contacts']:,}",
                  f"expected profit {theme.gbp(kpis['campaign_expected_profit'])}"),
    ]
)  # fmt: skip
for warning in warnings:
    st.warning(warning)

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
    st.download_button(
        "Download the executive brief (PDF)",
        pdf,
        file_name=f"{name.strip().replace(' ', '_') or 'store'}_customer_brief.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
    )
    contacts = customers.loc[customers["contact"]]
    key = "customer_key" if "customer_key" in contacts else "customer_id"
    export = contacts[
        [key, "segment", "risk_band", "p_churn", "expected_revenue_90d", "expected_profit"]
    ].sort_values("expected_profit", ascending=False)
    st.download_button(
        "Download the contact list (CSV)",
        export.to_csv(index=False).encode("utf-8"),
        file_name="contact_list.csv", mime="text/csv", width="stretch",
    )  # fmt: skip
    st.caption(
        "Churn risk uses a model trained on the reference retailer; value models are refitted "
        "on your own data. See the brief's methodology note."
    )

st.subheader("Highest-value customers at risk")
view = customers.assign(at_risk=customers["p_churn"] * customers["expected_spend_if_active"])
key = "customer_key" if "customer_key" in view else "customer_id"
st.dataframe(
    view.nlargest(25, "at_risk")[[key, "segment", "risk_band", "p_churn", "recency_days",
                                  "frequency", "gross_revenue", "at_risk"]].round(2),
    hide_index=True, width="stretch",
    column_config={"p_churn": st.column_config.NumberColumn("Churn risk", format="percent"),
                   "at_risk": st.column_config.NumberColumn("Revenue at risk (£)",
                                                            format="localized")},
)  # fmt: skip
