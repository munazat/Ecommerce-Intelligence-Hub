"""Point-in-time features computed in pandas, for scoring outside the warehouse.

``sql/gold/customer_snapshots.sql`` is the source of truth for every feature the models were
trained on. This module computes the *same* columns for arbitrary order lines and an arbitrary
as-of date, so that the API can score a customer from their raw order history and a new client
can be scored from an uploaded export -- neither of which goes through the monthly batch grid.

Two implementations of one definition is a classic source of training/serving skew, so the
duplication is policed rather than trusted: ``tests/test_online_features.py`` runs the real SQL
in DuckDB and this module on the same synthetic lines and requires identical output, column by
column. Change one without the other and that test fails.

Input columns (the ``fact_order_lines`` contract, minus warehouse bookkeeping):
``customer_id, invoice_no, invoice_date, stock_code, quantity, revenue, is_cancellation,
is_adjustment, is_product``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LINE_COLUMNS = (
    "customer_id",
    "invoice_no",
    "invoice_date",
    "stock_code",
    "quantity",
    "revenue",
    "is_cancellation",
    "is_adjustment",
    "is_product",
)

FEATURE_COLUMNS = (
    "first_invoice_date",
    "last_invoice_date",
    "recency_days",
    "tenure_days",
    "invoice_count",
    "frequency",
    "monetary",
    "line_count",
    "distinct_products",
    "active_days",
    "units",
    "net_revenue",
    "gross_revenue",
    "cancellation_line_count",
    "return_rate",
    "avg_days_between_orders",
    "was_active_in_prior_window",
)


def point_in_time_features(
    lines: pd.DataFrame, as_of: pd.Timestamp | str, *, horizon_days: int = 90
) -> pd.DataFrame:
    """One row per customer with any line strictly before ``as_of``; snapshot SQL semantics."""
    missing = [column for column in LINE_COLUMNS if column not in lines.columns]
    if missing:
        raise KeyError(f"Order lines are missing columns: {', '.join(missing)}")

    as_of = pd.Timestamp(as_of)
    history = lines.loc[lines["customer_id"].notna() & (lines["invoice_date"] < as_of)].copy()
    if history.empty:
        return pd.DataFrame(columns=["snapshot_date", "customer_id", *FEATURE_COLUMNS])

    purchase = ~history["is_cancellation"] & ~history["is_adjustment"]
    history["purchase_invoice"] = history["invoice_no"].where(purchase)
    history["gross_part"] = history["revenue"].where(purchase, 0.0)
    history["product_code"] = history["stock_code"].where(history["is_product"])
    history["invoice_day"] = history["invoice_date"].dt.normalize()
    window_start = as_of - pd.Timedelta(days=horizon_days)
    history["recent_purchase"] = purchase & (history["invoice_date"] >= window_start)

    grouped = history.groupby("customer_id", sort=True)
    out = pd.DataFrame(
        {
            "first_invoice_date": grouped["invoice_date"].min(),
            "last_invoice_date": grouped["invoice_date"].max(),
            "invoice_count": grouped["invoice_no"].nunique(),
            "frequency": grouped["purchase_invoice"].nunique(),
            "line_count": grouped.size(),
            "distinct_products": grouped["product_code"].nunique(),
            "active_days": grouped["invoice_day"].nunique(),
            "units": grouped["quantity"].sum().astype(float),
            "net_revenue": grouped["revenue"].sum(),
            "gross_revenue": grouped["gross_part"].sum(),
            "cancellation_line_count": grouped["is_cancellation"].sum().astype(float),
            "was_active_in_prior_window": grouped["recent_purchase"].any(),
        }
    )
    as_of_day = as_of.normalize()
    out["recency_days"] = (as_of_day - out["last_invoice_date"].dt.normalize()).dt.days
    out["tenure_days"] = (as_of_day - out["first_invoice_date"].dt.normalize()).dt.days
    out["monetary"] = out["gross_revenue"] / out["frequency"].where(out["frequency"] > 0)
    out["return_rate"] = out["cancellation_line_count"] / out["line_count"]
    span = (
        out["last_invoice_date"].dt.normalize() - out["first_invoice_date"].dt.normalize()
    ).dt.days
    out["avg_days_between_orders"] = np.where(
        out["frequency"] > 1, span / (out["frequency"] - 1).clip(lower=1), np.nan
    )
    out = out.reset_index()
    out.insert(0, "snapshot_date", as_of)
    return out.loc[:, ["snapshot_date", "customer_id", *FEATURE_COLUMNS]]
