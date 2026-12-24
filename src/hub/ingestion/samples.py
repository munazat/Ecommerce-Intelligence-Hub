"""Build the committed sample exports from the 200-customer reference extract.

``data/sample/online_retail_ii_sample.csv`` is 200 customers' order lines (195 of them with a
purchase) from the reference retailer in its own format. ``shopify_layout`` rewrites them the
way a Shopify orders export is actually laid out, so the sample tests the reading path a real
client's file takes rather than a renamed copy of the clean data:

* one row per line item, ``Name`` (the order number, e.g. ``#536409``) and ``Created at`` on
  every row, and order-level fields -- email, financial status, currency, subtotal, shipping,
  taxes, ``Total``, discount, billing country, refunded amount -- on the order's first row only;
* ``Total`` is the order total including shipping, the column that silently inflates revenue
  if it is read as a line total;
* a return is not a separate order: the reference retailer's "C" credit notes are attached to
  the customer's most recent earlier order as ``Refunded Amount``, with ``Financial Status``
  set to ``refunded`` or ``partially_refunded``, as Shopify records them;
* discount codes are **simulated** (the reference retailer recorded none), so the Discount Leak
  Check has something to read: a seeded share of first orders use ``WELCOME10`` and of repeat
  orders ``SPRING15`` or ``LOYAL10``. ``Subtotal`` and ``Total`` are after the discount, as in
  Shopify; line prices are the reference retailer's own.

    uv run python -m hub.ingestion.samples
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hub.analytics.data import PROJECT_ROOT

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
REFERENCE_SAMPLE = SAMPLE_DIR / "online_retail_ii_sample.csv"
SHOPIFY_SAMPLE = SAMPLE_DIR / "shopify_orders_sample.csv"

SHOPIFY_COLUMNS = (
    "Name", "Email", "Financial Status", "Paid at", "Currency", "Subtotal", "Shipping",
    "Taxes", "Total", "Discount Code", "Discount Amount", "Created at", "Lineitem quantity",
    "Lineitem name", "Lineitem price", "Lineitem sku", "Lineitem discount", "Billing Country",
    "Refunded Amount",
)  # fmt: skip
FIRST_ROW_ONLY = (
    "Email", "Financial Status", "Paid at", "Currency", "Subtotal", "Shipping", "Taxes",
    "Total", "Discount Code", "Discount Amount", "Billing Country", "Refunded Amount",
)  # fmt: skip


# Simulated codes: (code, share of the subtotal taken off). Seeded, so the sample is stable.
WELCOME = ("WELCOME10", 0.10)
REPEAT_CODES = (("SPRING15", 0.15), ("LOYAL10", 0.10))
WELCOME_SHARE = 0.30
REPEAT_SHARE = 0.15
DISCOUNT_SEED = 2024


def _simulated_discounts(orders: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(DISCOUNT_SEED)
    first = ~orders["customer"].duplicated()
    draw = rng.random(len(orders))
    pick = rng.integers(0, len(REPEAT_CODES), len(orders))
    code = np.where(first & (draw < WELCOME_SHARE), WELCOME[0], "")
    rate = np.where(first & (draw < WELCOME_SHARE), WELCOME[1], 0.0)
    repeat = ~first & (draw < REPEAT_SHARE)
    code = np.where(repeat, np.array([c for c, _ in REPEAT_CODES])[pick], code)
    rate = np.where(repeat, np.array([r for _, r in REPEAT_CODES])[pick], rate)
    amount = (orders["subtotal"] * rate).round(2)
    return pd.Series(code, index=orders.index), amount


def _money(value: float) -> str:
    return f"{value:.2f}"


def shopify_layout(reference: pd.DataFrame) -> pd.DataFrame:
    """Rewrite reference-format order lines as a Shopify orders export."""
    lines = reference.copy()
    lines["Invoice"] = lines["Invoice"].astype(str)
    lines["InvoiceDate"] = pd.to_datetime(lines["InvoiceDate"])
    lines["Quantity"] = lines["Quantity"].astype(float)
    lines["Price"] = lines["Price"].astype(float)
    lines["value"] = lines["Quantity"] * lines["Price"]
    lines = lines.loc[lines["Customer ID"].notna()]
    credit = lines["Invoice"].str.startswith("C")

    purchases = lines.loc[~credit & (lines["Quantity"] > 0)]
    orders = (
        purchases.groupby("Invoice", sort=False)
        .agg(customer=("Customer ID", "first"), date=("InvoiceDate", "first"),
             subtotal=("value", "sum"), country=("Country", "first"))
        .reset_index()
        .sort_values("date", kind="stable")
    )  # fmt: skip
    orders["refunded"] = 0.0

    # Attach each credit note to the customer's latest order placed before it.
    credits = (
        lines.loc[credit]
        .groupby("Invoice")
        .agg(customer=("Customer ID", "first"), date=("InvoiceDate", "first"),
             amount=("value", lambda v: float(np.abs(v).sum())))
    )  # fmt: skip
    for row in credits.itertuples():
        earlier = orders.index[(orders["customer"] == row.customer) & (orders["date"] <= row.date)]
        if len(earlier):
            orders.loc[earlier[-1], "refunded"] += row.amount

    orders["code"], orders["discount"] = _simulated_discounts(orders)
    orders["paid"] = orders["subtotal"] - orders["discount"]
    orders["refunded"] = np.minimum(orders["refunded"], orders["paid"]).round(2)
    orders["shipping"] = np.where(orders["subtotal"] < 100, 4.95, 0.0)
    orders["total"] = orders["paid"] + orders["shipping"]
    orders["status"] = np.select(
        [orders["refunded"] >= orders["paid"] - 0.005, orders["refunded"] > 0],
        ["refunded", "partially_refunded"],
        "paid",
    )
    by_invoice = orders.set_index("Invoice")

    out = purchases.loc[purchases["Invoice"].isin(by_invoice.index)].copy()
    order = by_invoice.loc[out["Invoice"]]
    created = out["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S +0000")
    frame = pd.DataFrame(
        {
            "Name": "#" + out["Invoice"],
            "Email": "customer-"
            + out["Customer ID"].astype(float).astype(int).astype(str)
            + "@example.com",
            "Financial Status": order["status"].to_numpy(),
            "Paid at": created.to_numpy(),
            "Currency": "GBP",
            "Subtotal": order["paid"].map(_money).to_numpy(),
            "Shipping": order["shipping"].map(_money).to_numpy(),
            "Taxes": (order["paid"] / 6).map(_money).to_numpy(),
            "Total": order["total"].map(_money).to_numpy(),
            "Discount Code": order["code"].to_numpy(),
            "Discount Amount": order["discount"].map(_money).to_numpy(),
            "Created at": created.to_numpy(),
            "Lineitem quantity": out["Quantity"].astype(int).to_numpy(),
            "Lineitem name": out["Description"].to_numpy(),
            "Lineitem price": out["Price"].map(_money).to_numpy(),
            "Lineitem sku": out["StockCode"].to_numpy(),
            "Lineitem discount": "0.00",
            "Billing Country": out["Country"].to_numpy(),
            "Refunded Amount": order["refunded"].map(_money).to_numpy(),
        }
    ).reset_index(drop=True)
    later = frame["Name"].duplicated()
    frame.loc[later, list(FIRST_ROW_ONLY)] = ""
    return frame.loc[:, list(SHOPIFY_COLUMNS)]


def main() -> None:
    reference = pd.read_csv(REFERENCE_SAMPLE, dtype={"Invoice": str, "StockCode": str})
    frame = shopify_layout(reference)
    frame.to_csv(SHOPIFY_SAMPLE, index=False)
    print(f"[samples] wrote {len(frame):,} lines, {frame['Name'].nunique():,} orders")


if __name__ == "__main__":
    main()
