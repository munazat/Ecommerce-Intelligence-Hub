"""Bring-your-own-data: score a new store's customers from a plain order export.

This is the module that turns the project from a case study into a service. A prospective
client exports their order lines from Shopify, WooCommerce, or any system that can write a
CSV; ``load_orders`` recognises the columns, ``standardise`` maps them onto the warehouse's
order-line contract, and ``analyse`` returns the same customer-level outputs the reference
retailer gets: churn risk with reasons, 90-day value, segment, and an expected-profit contact
list.

What transfers and what does not is stated, not glossed over:

* **BG/NBD and Gamma-Gamma are refitted on the client's own data.** They are unsupervised --
  they need purchase histories, not labels -- so they adapt to a new store's buying rhythm on
  day one. Their 90-day expected value and P(alive) are the client's own numbers.
* **The LightGBM churn model is the reference retailer's**, applied as a transfer model. Its
  features are rhythm-relative (overdue ratio, orders per month), which travels better than raw
  thresholds, but a store with a different purchase cycle will be miscalibrated until it is
  retrained. ``analyse`` reports a warning when the client's median purchase gap is far from
  the reference retailer's, and ``hub.models.train`` retrains end to end once a client has
  fifteen months of history.
* **Segments** use the reference centroids, so labels mean the same thing across clients and
  can be compared; ``segment_basis`` in the output says so.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hub.decision import targeting
from hub.features.online import point_in_time_features
from hub.ingestion.silver import NON_PRODUCT_STOCK_CODES
from hub.models.clv_probabilistic import ProbabilisticCLV, fit_probabilistic_clv
from hub.models.scoring import ScoringBundle, risk_band

REQUIRED = ("invoice_no", "invoice_date", "customer_id", "quantity")

# Header names seen in the wild, lower-cased with spaces and punctuation collapsed. The first
# match wins, so more specific names come first.
ALIASES: dict[str, tuple[str, ...]] = {
    "invoice_no": ("invoice", "invoiceno", "invoice_no", "order_id", "orderid", "order_number",
                   "name", "order", "transaction_id"),
    "invoice_date": ("invoicedate", "invoice_date", "created_at", "order_date", "date",
                     "paid_at", "processed_at", "timestamp"),
    "customer_id": ("customer_id", "customerid", "customer", "email", "customer_email",
                    "billing_email", "customer_user", "user_id", "client_id"),
    "stock_code": ("stockcode", "stock_code", "lineitem_sku", "sku", "product_id",
                   "variant_id", "item_code", "product_code"),
    "quantity": ("quantity", "lineitem_quantity", "qty", "units", "item_quantity"),
    "unit_price": ("price", "unit_price", "lineitem_price", "item_price", "item_cost",
                   "unitprice"),
    "revenue": ("revenue", "line_total", "total", "subtotal", "amount", "sales"),
    "status": ("status", "financial_status", "order_status"),
    "description": ("description", "lineitem_name", "product_name", "item_name", "title"),
    "country": ("country", "billing_country", "shipping_country"),
}  # fmt: skip

REFUND_STATUSES = {"refunded", "cancelled", "canceled", "voided", "returned", "partially_refunded"}

# Reference retailer's median per-customer average gap between orders, in days, among repeat
# buyers at the 2011-12-01 scoring snapshot (artifacts/scored_customers.parquet). This is the
# same statistic ``analyse`` computes for a client, so the two are comparable; the Phase 3
# figure of 31 days is the median over individual gaps, which frequent buyers dominate.
REFERENCE_MEDIAN_GAP_DAYS = 74.0


def _normalise(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(name).strip().lower()).strip("_")


def missing_fields(mapping: dict[str, str]) -> list[str]:
    """Required fields a mapping does not cover, in words a user can act on."""
    missing = [name for name in REQUIRED if name not in mapping]
    if "unit_price" not in mapping and "revenue" not in mapping:
        missing.append("unit_price or revenue")
    return missing


def infer_mapping(columns: list[str] | pd.Index, *, strict: bool = True) -> dict[str, str]:
    """Map canonical fields to the export's own column names.

    With ``strict=False`` a partial mapping is returned instead of raising, so an interface
    can pre-fill what was recognised and ask the user for the rest.
    """
    normalised = {_normalise(column): column for column in columns}
    mapping: dict[str, str] = {}
    for field_name, candidates in ALIASES.items():
        for candidate in candidates:
            if candidate in normalised and normalised[candidate] not in mapping.values():
                mapping[field_name] = normalised[candidate]
                break
    missing = missing_fields(mapping)
    if missing and strict:
        raise ValueError(
            "Could not find columns for: " + ", ".join(missing) + ". "
            f"Columns present: {', '.join(map(str, columns))}. Pass an explicit mapping."
        )
    return mapping


def load_orders(source: str | Path | bytes | io.IOBase) -> pd.DataFrame:
    """Read a CSV or Excel export from a path or an uploaded file's bytes."""
    if isinstance(source, bytes):
        # Uploaded bytes carry no file name, so the format is read from the signature:
        # xlsx files are zip archives, legacy xls files are OLE compound documents.
        is_excel = source.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0"))
        buffer = io.BytesIO(source)
        return pd.read_excel(buffer) if is_excel else pd.read_csv(buffer, low_memory=False)
    name = str(getattr(source, "name", source)).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(source)
    return pd.read_csv(source, low_memory=False)


@dataclass(frozen=True)
class StandardisedOrders:
    lines: pd.DataFrame
    mapping: dict[str, str]
    customer_keys: pd.Series
    dropped_rows: int
    notes: tuple[str, ...] = ()


def standardise(raw: pd.DataFrame, mapping: dict[str, str] | None = None) -> StandardisedOrders:
    """Map an export onto the order-line contract the features and models expect.

    Refunds are recognised by any of: a 'C'-prefixed invoice (the reference retailer's
    convention), a negative quantity, or a refund/cancel status. Customer identifiers may be
    emails or strings; they are replaced by integer ids and the original key is kept alongside
    so results can be joined back to the client's CRM.
    """
    mapping = mapping or infer_mapping(raw.columns)
    frame = pd.DataFrame({key: raw[source] for key, source in mapping.items()})
    notes = []

    frame["invoice_date"] = pd.to_datetime(frame["invoice_date"], errors="coerce", utc=True)
    frame["invoice_date"] = frame["invoice_date"].dt.tz_convert(None)
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce")
    if "unit_price" in frame:
        frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="coerce")
    if "revenue" in frame:
        frame["revenue"] = pd.to_numeric(frame["revenue"], errors="coerce")
    else:
        frame["revenue"] = frame["quantity"] * frame["unit_price"]
        notes.append("Line revenue computed as quantity x unit price.")

    before = len(frame)
    frame = frame.dropna(subset=["invoice_date", "customer_id", "quantity", "revenue"])
    frame = frame.loc[frame["customer_id"].astype(str).str.strip() != ""]
    dropped = before - len(frame)
    if dropped:
        notes.append(f"{dropped:,} rows without a date, customer, quantity or value were dropped.")

    invoice = frame["invoice_no"].astype(str)
    status = (
        frame["status"].astype(str).str.lower()
        if "status" in frame
        else pd.Series("", index=frame.index)
    )
    frame["is_cancellation"] = (
        invoice.str.upper().str.startswith("C")
        | (frame["quantity"] < 0)
        | status.isin(REFUND_STATUSES)
    )
    # Refund lines are stored as negative quantity and value whatever the export's sign convention.
    frame.loc[frame["is_cancellation"], "quantity"] = -frame.loc[
        frame["is_cancellation"], "quantity"
    ].abs()
    frame.loc[frame["is_cancellation"], "revenue"] = -frame.loc[
        frame["is_cancellation"], "revenue"
    ].abs()
    frame["is_adjustment"] = invoice.str.upper().str.startswith("A") & invoice.str[1:].str.isdigit()
    stock = (
        frame["stock_code"].astype(str)
        if "stock_code" in frame
        else pd.Series("ITEM", index=frame.index)
    )
    frame["stock_code"] = stock
    frame["is_product"] = ~stock.str.upper().isin(NON_PRODUCT_STOCK_CODES)
    frame["invoice_no"] = invoice

    keys = frame["customer_id"].astype(str).str.strip()
    codes, uniques = pd.factorize(keys, sort=True)
    frame["customer_id"] = pd.array(codes + 1, dtype="Int64")
    customer_keys = pd.Series(
        uniques, index=pd.RangeIndex(1, len(uniques) + 1), name="customer_key"
    )

    columns = ["customer_id", "invoice_no", "invoice_date", "stock_code", "quantity", "revenue",
               "is_cancellation", "is_adjustment", "is_product"]  # fmt: skip
    extra = [column for column in ("country", "description") if column in frame]
    lines = frame.loc[:, columns + extra].sort_values("invoice_date").reset_index(drop=True)
    return StandardisedOrders(lines, mapping, customer_keys, dropped, tuple(notes))


@dataclass
class ClientAnalysis:
    as_of: pd.Timestamp
    customers: pd.DataFrame
    kpis: dict[str, Any]
    probabilistic: ProbabilisticCLV | None
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _kpis(lines: pd.DataFrame) -> dict[str, Any]:
    purchases = lines.loc[~lines["is_cancellation"] & ~lines["is_adjustment"]]
    orders = purchases.groupby("invoice_no").agg(
        customer=("customer_id", "first"), value=("revenue", "sum")
    )
    per_customer = orders.groupby("customer").size()
    gross = float(purchases["revenue"].sum())
    refunds = float(-lines.loc[lines["is_cancellation"], "revenue"].sum())
    return {
        "first_order": lines["invoice_date"].min(),
        "last_order": lines["invoice_date"].max(),
        "customers": int(lines["customer_id"].nunique()),
        "orders": int(len(orders)),
        "gross_revenue": gross,
        "refunds": refunds,
        "net_revenue": gross - refunds,
        "average_order_value": float(orders["value"].mean()) if len(orders) else float("nan"),
        "repeat_purchase_rate": float((per_customer > 1).mean())
        if len(per_customer)
        else float("nan"),
    }


def analyse(
    lines: pd.DataFrame,
    bundle: ScoringBundle,
    *,
    as_of: pd.Timestamp | str | None = None,
    assumptions: targeting.CampaignAssumptions | None = None,
    customer_keys: pd.Series | None = None,
) -> ClientAnalysis:
    """Score every customer in a client's order history as of ``as_of`` (default: day after the
    last order)."""
    assumptions = assumptions or targeting.CampaignAssumptions()
    as_of = (
        pd.Timestamp(as_of)
        if as_of is not None
        else (lines["invoice_date"].max().normalize() + pd.Timedelta(days=1))
    )
    features = point_in_time_features(lines, as_of)
    features = features.loc[features["frequency"] > 0].reset_index(drop=True)
    if features.empty:
        raise ValueError("No customer has a purchase before the as-of date.")

    warnings: list[str] = []
    notes = [
        "BG/NBD and Gamma-Gamma were fitted on this store's own purchase histories.",
        "Churn risk uses the reference retailer's LightGBM model (transfer model).",
    ]
    probabilistic = None
    try:
        probabilistic = fit_probabilistic_clv(features)
    except (ValueError, FloatingPointError) as error:
        warnings.append(f"Probabilistic models could not be fitted on this data ({error}).")

    scored = bundle.score(features)
    if probabilistic is not None:
        own = probabilistic.score(features)
        scored["p_alive"] = own["p_alive"]
        scored["expected_purchases_90d"] = own["expected_purchases"]
        scored["clv_bgnbd_90d"] = own["clv_bgnbd"]

    median_gap = float(features["avg_days_between_orders"].median())
    if np.isfinite(median_gap) and not 0.5 <= median_gap / REFERENCE_MEDIAN_GAP_DAYS <= 2.0:
        warnings.append(
            f"This store's median gap between orders is {median_gap:.0f} days against "
            f"{REFERENCE_MEDIAN_GAP_DAYS:.0f} for the reference retailer, so transferred churn "
            "probabilities are likely miscalibrated. Rank order is more reliable than the "
            "probabilities themselves until the model is retrained on this store's history."
        )
    history_days = (lines["invoice_date"].max() - lines["invoice_date"].min()).days
    if history_days < 365:
        warnings.append(
            f"Only {history_days} days of history: seasonality cannot be learned and "
            "one-time buyers dominate. Treat 90-day values as indicative."
        )

    economics = targeting.expected_profit(
        scored["p_churn"], scored["expected_spend_if_active"], assumptions
    )
    customers = pd.concat(
        [features, scored.drop(columns=["customer_id"], errors="ignore"), economics], axis=1
    )
    customers["risk_band"] = risk_band(customers["p_churn"].to_numpy())
    customers["contact"] = customers["expected_profit"] > 0
    if customer_keys is not None:
        customers.insert(1, "customer_key", customers["customer_id"].map(customer_keys))
    kpis = _kpis(lines)
    kpis.update(
        {
            "as_of": as_of,
            "scored_customers": len(customers),
            "expected_revenue_90d": float(customers["expected_revenue_90d"].sum()),
            "high_risk_customers": int((customers["risk_band"] == "high").sum()),
            "recommended_contacts": int(customers["contact"].sum()),
            "campaign_expected_profit": float(
                customers.loc[customers["contact"], "expected_profit"].sum()
            ),
            "segment_basis": "reference retailer centroids",
        }
    )
    return ClientAnalysis(as_of, customers, kpis, probabilistic, warnings, notes)
