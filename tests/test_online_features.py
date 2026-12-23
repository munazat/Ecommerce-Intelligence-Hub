"""Training/serving parity: pandas features must equal the snapshot SQL, column by column.

The SQL in ``sql/gold/customer_snapshots.sql`` is executed for real in DuckDB on synthetic
order lines that exercise every branch -- refunds, adjustments, non-product lines, same-day
invoices, single-purchase and refund-only customers, lines exactly on the snapshot boundary --
and ``hub.features.online`` is run on the same lines. Any drift between the two fails here.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from hub.features.online import FEATURE_COLUMNS, point_in_time_features
from hub.features.snapshots import SQL_DIR


def synthetic_lines(seed: int = 0, customers: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    invoice = 100000
    start = pd.Timestamp("2010-01-01")
    for customer in range(customers):
        for _ in range(int(rng.integers(1, 9))):
            invoice += 1
            date = start + pd.Timedelta(minutes=int(rng.integers(0, 60 * 24 * 420)))
            kind = rng.random()
            is_cancellation = kind < 0.1
            is_adjustment = 0.1 <= kind < 0.13
            for _ in range(int(rng.integers(1, 5))):
                quantity = int(rng.integers(1, 30))
                price = float(rng.choice([0.85, 1.25, 2.95, 12.75]))
                is_product = rng.random() > 0.05
                sign = -1 if is_cancellation else 1
                rows.append(
                    {
                        "customer_id": customer,
                        "invoice_no": ("C" if is_cancellation else "") + str(invoice),
                        "invoice_date": date,
                        "stock_code": str(rng.integers(20000, 20040)) if is_product else "POST",
                        "quantity": sign * quantity,
                        "revenue": sign * quantity * price,
                        "is_cancellation": is_cancellation,
                        "is_adjustment": is_adjustment,
                        "is_product": is_product,
                    }
                )
    # A line exactly on a snapshot boundary must count as label, not feature.
    rows.append({**rows[0], "invoice_no": "999999", "invoice_date": pd.Timestamp("2010-09-01")})
    # A refund-only customer.
    rows.append({**rows[0], "customer_id": 9999, "invoice_no": "C999998", "quantity": -1,
                 "revenue": -5.0, "is_cancellation": True})  # fmt: skip
    frame = pd.DataFrame(rows)
    frame["customer_id"] = frame["customer_id"].astype("Int64")
    return frame


def run_snapshot_sql(lines: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        con.register("fact_order_lines_src", lines)
        con.execute("CREATE VIEW fact_order_lines AS SELECT * FROM fact_order_lines_src")
        con.execute((SQL_DIR / "customer_snapshots.sql").read_text(encoding="utf-8"))
        return con.execute("SELECT * FROM customer_snapshots").df()
    finally:
        con.close()


@pytest.mark.parametrize("snapshot", ["2010-04-01", "2010-09-01", "2011-01-01"])
def test_pandas_features_match_the_snapshot_sql(snapshot: str) -> None:
    lines = synthetic_lines()
    sql = run_snapshot_sql(lines)
    sql = sql.loc[pd.to_datetime(sql["snapshot_date"]) == pd.Timestamp(snapshot)]
    online = point_in_time_features(lines, snapshot)

    assert len(sql) == len(online) > 0
    sql = sql.sort_values("customer_id").reset_index(drop=True)
    online = online.sort_values("customer_id").reset_index(drop=True)
    assert sql["customer_id"].astype(int).tolist() == online["customer_id"].astype(int).tolist()
    for column in FEATURE_COLUMNS:
        left, right = sql[column], online[column]
        if np.issubdtype(np.asarray(right).dtype, np.datetime64):
            assert (pd.to_datetime(left) == pd.to_datetime(right)).all(), column
        elif right.dtype == bool:
            assert left.astype(bool).tolist() == right.tolist(), column
        else:
            np.testing.assert_allclose(
                left.astype(float).to_numpy(), right.astype(float).to_numpy(), equal_nan=True,
                err_msg=column,
            )  # fmt: skip


def test_lines_on_or_after_the_as_of_date_are_ignored() -> None:
    lines = synthetic_lines()
    before = point_in_time_features(lines, "2010-09-01")
    later = lines.assign(invoice_date=lines["invoice_date"].where(
        lines["invoice_date"] < "2010-09-01", pd.Timestamp("2010-09-15")))  # fmt: skip
    after_mutation = point_in_time_features(later, "2010-09-01")

    pd.testing.assert_frame_equal(before, after_mutation)


def test_missing_columns_are_named() -> None:
    with pytest.raises(KeyError, match="is_product"):
        point_in_time_features(synthetic_lines().drop(columns="is_product"), "2010-09-01")


def test_no_history_returns_an_empty_frame_with_the_right_columns() -> None:
    empty = point_in_time_features(synthetic_lines(), "2009-01-01")
    assert empty.empty
    assert set(FEATURE_COLUMNS) <= set(empty.columns)
