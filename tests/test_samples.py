"""The committed Shopify sample is exactly what the generator produces.

The landing page, the sample brief and the upload page's demo all read
``data/sample/shopify_orders_sample.csv``. Rebuilding it must give the same file, so a change
to the generator cannot silently move the numbers shown to clients.
"""

from __future__ import annotations

import pandas as pd

from hub.ingestion import samples


def _read(path_or_buffer) -> pd.DataFrame:
    return pd.read_csv(path_or_buffer, dtype=str, keep_default_na=False)


def test_shopify_sample_rebuilds_identically(tmp_path):
    reference = pd.read_csv(samples.REFERENCE_SAMPLE, dtype={"Invoice": str, "StockCode": str})
    rebuilt = samples.shopify_layout(reference)
    out = tmp_path / "rebuilt.csv"
    rebuilt.to_csv(out, index=False)
    pd.testing.assert_frame_equal(_read(out), _read(samples.SHOPIFY_SAMPLE))


def test_shopify_sample_keeps_the_export_layout():
    frame = _read(samples.SHOPIFY_SAMPLE)
    assert tuple(frame.columns) == samples.SHOPIFY_COLUMNS
    later_rows = frame["Name"].duplicated()
    for column in samples.FIRST_ROW_ONLY:
        assert (frame.loc[later_rows, column] == "").all(), column
    codes = set(frame["Discount Code"]) - {""}
    assert codes <= {samples.WELCOME[0], *(code for code, _ in samples.REPEAT_CODES)}
    # Totals are after the discount and refunds never exceed what was paid.
    orders = frame.loc[~later_rows]
    total = pd.to_numeric(orders["Total"])
    refunded = pd.to_numeric(orders["Refunded Amount"].replace("", "0"))
    assert (refunded <= total + 0.005).all()
