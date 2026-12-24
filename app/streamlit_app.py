"""Ecommerce Intelligence Hub: the stakeholder dashboard.

    uv run streamlit run app/streamlit_app.py

Every page reads committed artifacts (model outputs, forecasts and compact aggregates), so
the app opens from a fresh clone with no warehouse and no training run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
# src/ too, so the app runs on hosts that install the dependencies but not the package itself.
for path in (APP_DIR, APP_DIR.parent / "src"):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hubui import theme  # noqa: E402

st.set_page_config(
    page_title="Ecommerce Intelligence Hub",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="auto",  # collapsed on phones, open on wide screens
)
theme.apply()

views = APP_DIR / "views"
pages = {
    "Overview": [
        st.Page(views / "overview.py", title="Executive overview", icon=":material/insights:",
                default=True),
        st.Page(views / "cohorts.py", title="Cohorts & retention", icon=":material/grid_on:"),
        st.Page(views / "segments.py", title="Segments", icon=":material/donut_small:"),
    ],
    "Decide": [
        st.Page(views / "customer.py", title="Customer 360", icon=":material/person_search:"),
        st.Page(views / "campaign.py", title="Campaign optimizer", icon=":material/target:"),
        st.Page(views / "forecast.py", title="Revenue forecast", icon=":material/trending_up:"),
    ],
    "Trust": [
        st.Page(views / "health.py", title="Model health", icon=":material/monitor_heart:"),
    ],
    "Your data": [
        st.Page(views / "upload.py", title="Analyse your store", icon=":material/upload_file:"),
        st.Page(views / "result.py", title="Read my result", icon=":material/fact_check:"),
    ],
}  # fmt: skip

with st.sidebar:
    st.markdown("### ◆ Intelligence Hub")
    st.caption(
        "Customer analytics for online retailers: who will churn, what they are worth, "
        "whom to contact and what next quarter brings."
    )

st.navigation(pages).run()

with st.sidebar:
    st.divider()
    st.caption(
        "Reference data: Online Retail II (UCI, CC BY 4.0), a UK giftware retailer, "
        "Dec 2009 - Dec 2011. Scored 1 Dec 2011."
    )
