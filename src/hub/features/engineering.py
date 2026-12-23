"""Model features derived from ``customer_snapshots``, and nothing else.

Every column here is a deterministic function of one snapshot row, so the leakage guarantee
proved for the snapshot table carries straight through: if the inputs only see the past, so
does anything computed from them. No feature looks across rows, across customers or across
snapshot dates -- a cross-row statistic such as "percentile of revenue among all customers"
would be computed from the whole training frame and quietly leak the test window's
population into training.

The derived features exist because trees split on one column at a time. "Overdue" is a
ratio -- days since the last order against the customer's own usual gap -- and a tree can
only approximate a ratio with a staircase of splits over both inputs, so handing it the ratio
directly is cheaper than hoping it learns one. Feature importances are reported in
``reports/models.json``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE_FEATURES = (
    "recency_days",
    "tenure_days",
    "frequency",
    "invoice_count",
    "monetary",
    "line_count",
    "distinct_products",
    "active_days",
    "units",
    "net_revenue",
    "gross_revenue",
    "return_rate",
    "avg_days_between_orders",
)

DERIVED_FEATURES = (
    "overdue_ratio",
    "orders_per_month",
    "revenue_per_month",
    "lines_per_order",
    "is_single_purchase",
    "snapshot_month",
)

FEATURES = BASE_FEATURES + DERIVED_FEATURES

FEATURE_DESCRIPTIONS = {
    "recency_days": "days since the last order",
    "tenure_days": "days since the first order",
    "frequency": "number of purchase orders",
    "invoice_count": "number of invoices, refunds included",
    "monetary": "average order value",
    "line_count": "number of order lines",
    "distinct_products": "number of distinct products bought",
    "active_days": "number of distinct days with an invoice",
    "units": "units bought, net of returns",
    "net_revenue": "lifetime revenue, net of returns",
    "gross_revenue": "lifetime revenue before returns",
    "return_rate": "share of order lines that were returned",
    "avg_days_between_orders": "usual gap between orders",
    "overdue_ratio": "how overdue the next order is versus the customer's usual gap",
    "orders_per_month": "orders per month of tenure",
    "revenue_per_month": "revenue per month of tenure",
    "lines_per_order": "basket breadth (lines per order)",
    "is_single_purchase": "has bought only once",
    "snapshot_month": "calendar month (seasonality)",
}

_DAYS_PER_MONTH = 30.4375


def build_features(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Return the model matrix, one row per input row, in ``FEATURES`` order.

    Missing ``avg_days_between_orders`` (single-purchase customers) stays missing: LightGBM
    routes nulls down a learned branch, which is better than any imputed constant, and the
    explicit ``is_single_purchase`` flag keeps the case visible to linear baselines too.
    """
    missing = [column for column in BASE_FEATURES if column not in snapshots.columns]
    if missing:
        raise KeyError(f"Snapshot frame is missing feature columns: {', '.join(missing)}")

    out = snapshots.loc[:, list(BASE_FEATURES)].astype(float).copy()
    months = np.maximum(out["tenure_days"], 1.0) / _DAYS_PER_MONTH
    gap = out["avg_days_between_orders"]

    # For a single-purchase customer the "usual gap" is unknown; their tenure is the only gap
    # observed so far, so the ratio is 1 at most -- which is what the flag then disambiguates.
    usual_gap = gap.fillna(np.maximum(out["tenure_days"], 1.0)).clip(lower=1.0)
    out["overdue_ratio"] = out["recency_days"] / usual_gap
    out["orders_per_month"] = out["frequency"] / months
    out["revenue_per_month"] = out["gross_revenue"] / months
    out["lines_per_order"] = out["line_count"] / np.maximum(out["invoice_count"], 1.0)
    out["is_single_purchase"] = (out["frequency"] <= 1).astype(float)
    if "snapshot_date" in snapshots.columns:
        out["snapshot_month"] = pd.to_datetime(snapshots["snapshot_date"]).dt.month.astype(float)
    else:
        out["snapshot_month"] = np.nan
    return out.loc[:, list(FEATURES)]


def linear_features(snapshots: pd.DataFrame) -> pd.DataFrame:
    """The same matrix shaped for a linear model: log-stabilised, imputed, no nulls.

    Used only by the logistic-regression baseline. Every count and money column is heavily
    right-skewed (frequency skew 11, revenue skew 24 -- see ``reports/segments.json``), and a
    linear model fitted on raw values would spend its whole capacity on a dozen wholesalers.
    """
    frame = build_features(snapshots)
    frame["avg_days_between_orders"] = frame["avg_days_between_orders"].fillna(frame["tenure_days"])
    frame["snapshot_month"] = frame["snapshot_month"].fillna(6.0)
    signed = ("net_revenue", "units")
    for column in frame.columns:
        if column in ("return_rate", "is_single_purchase", "snapshot_month"):
            continue
        if column in signed:
            frame[column] = np.sign(frame[column]) * np.log1p(frame[column].abs())
        else:
            frame[column] = np.log1p(frame[column].clip(lower=0.0))
    # Month as a cycle, so December sits next to January rather than eleven units away.
    angle = 2.0 * np.pi * (frame.pop("snapshot_month") - 1.0) / 12.0
    frame["month_sin"] = np.sin(angle)
    frame["month_cos"] = np.cos(angle)
    return frame
