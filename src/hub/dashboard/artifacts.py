"""Precompute the small tables the dashboard reads.

    uv run python -m hub.dashboard.artifacts

The warehouse is a million order lines and is rebuilt from a download, so it is not committed.
The dashboard must still open from a fresh clone and on a free hosting tier in seconds, so it
reads only these aggregates (a few MB in total) plus the committed model outputs. Every table
here is a pure function of the gold layer, so rebuilding it is always safe.

* ``monthly.parquet`` -- revenue, orders, customers and new customers per month and country,
  with an explicit ``All`` country so distinct-customer counts are never summed across
  countries.
* ``cohorts.parquet`` -- long-format cohort retention and revenue retention for three markets
  (All, United Kingdom, International), right-censored cells left out rather than zeroed.
* ``products_monthly.parquet`` -- monthly revenue by country for the 1,000 largest products,
  for the top-movers table.
* ``customer_orders.parquet`` -- order dates and values per identified customer, for the
  Customer 360 timeline.
"""

from __future__ import annotations

import pandas as pd

from hub.analytics.cohorts import build_cohorts
from hub.analytics.data import PROJECT_ROOT, load_table
from hub.analytics.metrics import is_reversal

DASHBOARD_DIR = PROJECT_ROOT / "artifacts" / "dashboard"
TOP_PRODUCTS = 1_000
HOME_MARKET = "United Kingdom"


def _month(dates: pd.Series) -> pd.Series:
    return dates.dt.to_period("M").dt.to_timestamp()


def monthly_by_country(orders: pd.DataFrame) -> pd.DataFrame:
    frame = orders.assign(month=_month(orders["invoice_date"]))
    ordinary = frame.loc[~is_reversal(frame)]
    first = (
        ordinary.loc[ordinary["customer_id"].notna()]
        .groupby("customer_id")["month"]
        .min()
        .rename("first_month")
    )
    frame = frame.join(first, on="customer_id")
    frame["is_new"] = frame["month"].eq(frame["first_month"])

    def summarise(group_keys: list[str], data: pd.DataFrame) -> pd.DataFrame:
        ordinary_rows = data.loc[~is_reversal(data)]
        revenue = data.groupby(group_keys).agg(
            net_revenue=("net_revenue", "sum"), gross_revenue=("gross_revenue", "sum")
        )
        counts = ordinary_rows.groupby(group_keys).agg(
            orders=("invoice_no", "nunique"), customers=("customer_id", "nunique")
        )
        new = (
            ordinary_rows.loc[ordinary_rows["is_new"]]
            .groupby(group_keys)["customer_id"]
            .nunique()
            .rename("new_customers")
        )
        return revenue.join(counts).join(new).fillna(0).reset_index()

    by_country = summarise(["month", "country"], frame)
    overall = summarise(["month"], frame).assign(country="All")
    out = pd.concat([overall, by_country], ignore_index=True)
    for column in ("orders", "customers", "new_customers"):
        out[column] = out[column].astype("int64")
    return out.sort_values(["country", "month"]).reset_index(drop=True)


def cohort_long(orders: pd.DataFrame) -> pd.DataFrame:
    markets = {
        "All": orders,
        HOME_MARKET: orders.loc[orders["country"] == HOME_MARKET],
        "International": orders.loc[orders["country"] != HOME_MARKET],
    }
    frames = []
    for market, subset in markets.items():
        tables = build_cohorts(subset)
        for metric, matrix in (
            ("retention", tables.retention),
            ("revenue_retention", tables.revenue_retention),
            ("revenue_per_customer", tables.revenue_per_customer),
        ):
            long = (
                matrix.rename_axis(index="cohort", columns="months_since")
                .stack()
                .rename("value")
                .dropna()  # cells not yet observable inside the data are omitted
            )
            frames.append(long.reset_index().assign(metric=metric, market=market))
        sizes = tables.cohort_sizes.rename("value").rename_axis("cohort").reset_index()
        frames.append(sizes.assign(months_since=-1, metric="cohort_size", market=market))
    out = pd.concat(frames, ignore_index=True)
    out["cohort"] = out["cohort"].astype(str)
    out["months_since"] = out["months_since"].astype("int64")
    return out[["market", "metric", "cohort", "months_since", "value"]]


def products_monthly(lines: pd.DataFrame, top: int = TOP_PRODUCTS) -> pd.DataFrame:
    products = lines.loc[lines["is_product"] & ~lines["is_adjustment"]]
    leaders = products.groupby("stock_code")["revenue"].sum().nlargest(top).index
    products = products.loc[products["stock_code"].isin(leaders)]
    names = (
        products.groupby("stock_code")["description"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else "")
        .rename("description")
    )
    monthly = (
        products.assign(month=_month(products["invoice_date"]))
        .groupby(["stock_code", "month", "country"])
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"))
        .reset_index()
        .join(names, on="stock_code")
    )
    return monthly


def customer_orders(orders: pd.DataFrame) -> pd.DataFrame:
    identified = orders.loc[orders["customer_id"].notna()]
    out = identified[["customer_id", "invoice_no", "invoice_date", "net_revenue"]].copy()
    out["customer_id"] = out["customer_id"].astype("int64")
    out["is_reversal"] = is_reversal(identified).to_numpy()
    return out.sort_values(["customer_id", "invoice_date"]).reset_index(drop=True)


def build(directory=DASHBOARD_DIR) -> dict[str, int]:
    directory.mkdir(parents=True, exist_ok=True)
    orders = load_table("fact_orders")
    lines = load_table("fact_order_lines")
    tables = {
        "monthly": monthly_by_country(orders),
        "cohorts": cohort_long(orders),
        "products_monthly": products_monthly(lines),
        "customer_orders": customer_orders(orders),
    }
    for name, table in tables.items():
        table.to_parquet(directory / f"{name}.parquet", index=False)
    return {name: len(table) for name, table in tables.items()}


def main() -> None:
    for name, rows in build().items():
        print(f"[dashboard] {name}: {rows:,} rows")


if __name__ == "__main__":
    main()
