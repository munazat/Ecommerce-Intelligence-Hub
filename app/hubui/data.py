"""Cached loaders. Every page reads committed artifacts only, so the app opens from a fresh
clone in seconds: no warehouse, no download, no training."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from hub.analytics.data import PROJECT_ROOT
from hub.models.scoring import ScoringBundle

ARTIFACTS = PROJECT_ROOT / "artifacts"
DASHBOARD = ARTIFACTS / "dashboard"
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"

# The data ends on 9 December 2011, so December is a partial month and is excluded from
# period comparisons by default instead of being shown as a collapse in trade.
DATA_THROUGH = pd.Timestamp("2011-12-09")


@st.cache_data(show_spinner=False)
def report(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def monthly() -> pd.DataFrame:
    return pd.read_parquet(DASHBOARD / "monthly.parquet")


@st.cache_data(show_spinner=False)
def cohorts() -> pd.DataFrame:
    return pd.read_parquet(DASHBOARD / "cohorts.parquet")


@st.cache_data(show_spinner=False)
def products() -> pd.DataFrame:
    return pd.read_parquet(DASHBOARD / "products_monthly.parquet")


@st.cache_data(show_spinner=False)
def customer_orders() -> pd.DataFrame:
    return pd.read_parquet(DASHBOARD / "customer_orders.parquet")


@st.cache_data(show_spinner=False)
def scored() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS / "scored_customers.parquet")


@st.cache_data(show_spinner=False)
def recommendations() -> pd.DataFrame:
    """Top five products each customer has not bought yet, by co-purchase similarity."""
    return pd.read_parquet(ARTIFACTS / "recommendations.parquet")


def offers(customer_ids: pd.Series, n: int = 3) -> pd.Series:
    """The first ``n`` recommended product names per customer, joined for a CSV column."""
    recs = recommendations()
    top = recs.loc[recs["rank"] <= n].groupby("customer_id")["description"].agg("; ".join)
    return customer_ids.map(top).fillna("")


@st.cache_data(show_spinner=False)
def forecast_tables() -> dict[str, pd.DataFrame]:
    names = ("weekly_revenue", "forecasts", "backtest", "scoreboard")
    return {name: pd.read_parquet(ARTIFACTS / "forecast" / f"{name}.parquet") for name in names}


@st.cache_resource(show_spinner=False)
def bundle() -> ScoringBundle:
    return ScoringBundle.load()


@st.cache_data(show_spinner=False)
def segment_strategy() -> pd.DataFrame:
    payload = report("segments")
    return pd.DataFrame(payload["strategy"])


def countries(top: int = 12) -> list[str]:
    """Countries ordered by revenue; the long tail is still selectable but listed last."""
    frame = monthly()
    totals = (
        frame.loc[frame["country"] != "All"]
        .groupby("country")["net_revenue"]
        .sum()
        .sort_values(ascending=False)
    )
    return list(totals.index)
