"""Tests for bring-your-own-data onboarding, including an end-to-end smoke test.

The smoke test runs the committed sample export through the committed model bundle -- the
same path a new client's file takes -- so CI proves the product works from a fresh clone, with
no warehouse and no download.
"""

from __future__ import annotations

import pandas as pd
import pytest

from hub import onboarding as ob
from hub.analytics.data import PROJECT_ROOT
from hub.models.scoring import ScoringBundle

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        (
            ["Name", "Email", "Financial Status", "Created at", "Lineitem quantity",
             "Lineitem price", "Lineitem sku"],
            {"invoice_no": "Name", "customer_id": "Email", "invoice_date": "Created at",
             "quantity": "Lineitem quantity", "unit_price": "Lineitem price",
             "status": "Financial Status"},
        ),
        (
            ["Order ID", "Order Date", "Billing Email", "SKU", "Quantity", "Item Cost"],
            {"invoice_no": "Order ID", "invoice_date": "Order Date",
             "customer_id": "Billing Email", "unit_price": "Item Cost"},
        ),
        (
            ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"],
            {"invoice_no": "Invoice", "customer_id": "Customer ID", "stock_code": "StockCode"},
        ),
    ],
)  # fmt: skip
def test_mapping_recognises_common_export_formats(columns, expected) -> None:
    mapping = ob.infer_mapping(columns)
    for key, value in expected.items():
        assert mapping[key] == value


def test_mapping_failure_names_what_is_missing() -> None:
    with pytest.raises(ValueError, match="customer_id"):
        ob.infer_mapping(["Order ID", "Order Date", "Quantity", "Price"])
    with pytest.raises(ValueError, match="unit_price or revenue"):
        ob.infer_mapping(["Order ID", "Order Date", "Email", "Quantity"])


def test_standardise_recognises_refunds_by_prefix_sign_or_status() -> None:
    raw = pd.DataFrame(
        {
            "Order": ["1001", "C1002", "1003", "1004", "1005"],
            "Date": ["2011-01-01", "2011-01-02", "2011-01-03", "2011-01-04", "bad date"],
            "Email": ["a@x.com", "a@x.com", "b@x.com", "b@x.com", "c@x.com"],
            "Quantity": [2, 1, -3, 1, 1],
            "Price": [10.0, 10.0, 5.0, 4.0, 1.0],
            "Status": ["paid", "paid", "paid", "refunded", "paid"],
        }
    )
    result = ob.standardise(raw)
    lines = result.lines

    assert result.dropped_rows == 1
    assert result.check.skipped == {"date not readable": 1}
    # The refunded order 1004 is a purchase plus an offsetting refund: it nets to zero
    # instead of subtracting its value from the customer's other spend.
    by_invoice = lines.groupby("invoice_no")["revenue"].sum()
    assert by_invoice.to_dict() == {
        "1001": 20.0, "C1002": -10.0, "1003": -15.0, "1004": 4.0, "1004-refund": -4.0,
    }  # fmt: skip
    assert lines.loc[lines["invoice_no"].isin(["C1002", "1003", "1004-refund"]),
                     "is_cancellation"].all()  # fmt: skip
    assert not lines.loc[lines["invoice_no"].isin(["1001", "1004"]), "is_cancellation"].any()
    assert result.customer_keys.tolist() == ["a@x.com", "b@x.com"]


def test_load_orders_reads_bytes_as_csv() -> None:
    frame = ob.load_orders(
        b"Invoice,InvoiceDate,Customer ID,Quantity,Price\n1,2011-01-01,5,1,2.5\n"
    )
    assert frame.shape == (1, 5)


@pytest.fixture(scope="module")
def bundle() -> ScoringBundle:
    return ScoringBundle.load()


@pytest.mark.parametrize("sample", ["online_retail_ii_sample.csv", "shopify_orders_sample.csv"])
def test_end_to_end_on_the_committed_samples(bundle: ScoringBundle, sample: str) -> None:
    standardised = ob.standardise(ob.load_orders(SAMPLE_DIR / sample))
    analysis = ob.analyse(standardised.lines, bundle, customer_keys=standardised.customer_keys)
    customers = analysis.customers

    assert analysis.kpis["customers"] == 195
    assert customers["p_churn"].between(0, 1).all()
    assert (customers["expected_revenue_90d"] >= 0).all()
    assert customers["segment"].notna().all()
    assert customers["customer_key"].notna().all()
    assert analysis.probabilistic is not None
    assert analysis.kpis["recommended_contacts"] == int(customers["contact"].sum())


def test_both_sample_formats_describe_the_same_customers(bundle: ScoringBundle) -> None:
    results, discounts = [], []
    for sample in ("online_retail_ii_sample.csv", "shopify_orders_sample.csv"):
        standardised = ob.standardise(ob.load_orders(SAMPLE_DIR / sample))
        results.append(ob.analyse(standardised.lines, bundle).kpis)
        discounts.append(float(standardised.orders["discount_amount"].sum()))

    # The Shopify sample attaches each credit note to an earlier order, as Shopify records a
    # refund; credit notes with no earlier order in the 200-customer extract have nowhere to
    # go, so refunds (and so net revenue and value) differ slightly by construction. Its
    # discount codes are simulated and come off revenue, so they are added back to compare.
    assert discounts[0] == 0.0
    assert discounts[1] > 0.0
    assert results[0]["gross_revenue"] == pytest.approx(results[1]["gross_revenue"] + discounts[1])
    for key in ("orders", "scored_customers"):
        assert results[0][key] == pytest.approx(results[1][key])
    for key in ("net_revenue", "expected_revenue_90d"):
        assert results[0][key] == pytest.approx(results[1][key], rel=0.05)


def test_short_or_unusual_histories_raise_warnings(bundle: ScoringBundle) -> None:
    rows = []
    for customer in range(40):
        for order in range(4):
            rows.append(
                {
                    "customer_id": customer,
                    "invoice_no": f"{customer}-{order}",
                    "invoice_date": pd.Timestamp("2011-01-01")
                    + pd.Timedelta(days=customer + 2 * order),
                    "stock_code": "SKU",
                    "quantity": 1,
                    "revenue": 20.0 + customer,
                    "is_cancellation": False,
                    "is_adjustment": False,
                    "is_product": True,
                }
            )
    lines = pd.DataFrame(rows).astype({"customer_id": "Int64"})
    analysis = ob.analyse(lines, bundle)

    joined = " ".join(analysis.warnings)
    assert "days of history" in joined
    assert "median gap" in joined


def test_uploaded_excel_bytes_are_read_as_excel(tmp_path):
    frame = pd.read_csv(SAMPLE_DIR / "shopify_orders_sample.csv").head(50)
    path = tmp_path / "orders.xlsx"
    frame.to_excel(path, index=False)
    loaded = ob.load_orders(path.read_bytes())
    assert list(loaded.columns) == list(frame.columns)
    assert len(loaded) == 50


def test_partial_mapping_reports_what_is_missing():
    columns = ["Ref", "When", "Email", "Qty", "Each"]
    with pytest.raises(ValueError, match="Could not find columns"):
        ob.infer_mapping(columns)
    partial = ob.infer_mapping(columns, strict=False)
    assert partial["customer_id"] == "Email"
    assert partial["quantity"] == "Qty"
    assert set(ob.missing_fields(partial)) == {
        "invoice_no",
        "invoice_date",
        "unit_price or revenue",
    }


def test_explicit_mapping_handles_unrecognised_headers():
    raw = pd.read_csv(SAMPLE_DIR / "shopify_orders_sample.csv")
    renamed = raw.rename(
        columns={"Name": "Ref", "Created at": "When", "Email": "Buyer",
                 "Lineitem quantity": "Qty", "Lineitem price": "Each"}
    )  # fmt: skip
    mapping = {"invoice_no": "Ref", "invoice_date": "When", "customer_id": "Buyer",
               "quantity": "Qty", "unit_price": "Each"}  # fmt: skip
    standardised = ob.standardise(renamed, mapping)
    assert standardised.lines["customer_id"].nunique() == raw["Email"].nunique()
