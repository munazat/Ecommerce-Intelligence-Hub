"""Uploads that look like real stores' files, not the clean data the demo was built on.

Each test reproduces a way a real export broke the upload path silently: an order total read as
a line total, blank order fields on later lines, refunds counted twice, day-first dates, prices
written as text, a store whose order numbers start with C, rupees read as pounds. The fixtures
are built from the committed Shopify-layout sample, so every variant describes the same
customers and the right answer is known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hub import onboarding as ob
from hub.analytics.data import PROJECT_ROOT
from hub.ingestion.samples import FIRST_ROW_ONLY
from hub.models.scoring import ScoringBundle

SHOPIFY = PROJECT_ROOT / "data" / "sample" / "shopify_orders_sample.csv"


@pytest.fixture(scope="module")
def shopify() -> pd.DataFrame:
    return ob.load_orders(SHOPIFY)


@pytest.fixture(scope="module")
def baseline(shopify: pd.DataFrame) -> ob.StandardisedOrders:
    return ob.standardise(shopify)


@pytest.fixture(scope="module")
def bundle() -> ScoringBundle:
    return ScoringBundle.load()


def _orders_frame(shopify: pd.DataFrame) -> pd.DataFrame:
    """Order-level fields filled onto every line, as some exports and spreadsheets do."""
    frame = shopify.replace("", np.nan)
    fields = list(FIRST_ROW_ONLY)
    frame[fields] = frame.groupby("Name")[fields].ffill()
    return frame.fillna("")


def test_shopify_layout_reads_every_line_at_line_value(
    shopify: pd.DataFrame, baseline: ob.StandardisedOrders
) -> None:
    check = baseline.check
    assert check.rows_read == len(shopify)
    assert check.rows_skipped == 0
    assert check.acceptable
    assert check.currency == "GBP"
    assert check.date_order == "year-month-day"
    # Revenue is quantity x line price less the order's discount: the Total column (with
    # shipping) is never used.
    prices = shopify["Lineitem price"].astype(float) * shopify["Lineitem quantity"].astype(float)
    discounts = pd.to_numeric(shopify["Discount Amount"], errors="coerce").sum()
    assert discounts > 0
    assert check.gross_revenue == pytest.approx(prices.sum() - discounts)
    totals = pd.to_numeric(shopify["Total"], errors="coerce").sum()
    assert check.gross_revenue < totals


def test_blank_order_fields_on_later_lines_are_filled_down(baseline) -> None:
    lines = baseline.lines
    per_order = lines.loc[~lines["is_cancellation"]].groupby("invoice_no")["customer_id"]
    assert (per_order.nunique() == 1).all()
    assert lines["customer_id"].notna().all()


def test_order_fields_on_every_line_give_the_same_answer(shopify, baseline) -> None:
    repeated = ob.standardise(_orders_frame(shopify)).check
    assert repeated.gross_revenue == pytest.approx(baseline.check.gross_revenue)
    # A refunded order is netted off once, not once per line.
    assert repeated.refunds == pytest.approx(baseline.check.refunds)


def test_refunds_are_counted_once(shopify, baseline) -> None:
    first_rows = shopify.loc[shopify["Financial Status"] != ""]
    refunded = pd.to_numeric(first_rows["Refunded Amount"]).sum()
    assert baseline.check.refunds == pytest.approx(refunded, rel=1e-6)
    assert baseline.check.net_revenue == pytest.approx(
        baseline.check.gross_revenue - refunded, rel=1e-6
    )


def test_partial_refunds_without_an_amount_are_flagged(shopify) -> None:
    check = ob.standardise(shopify.drop(columns=["Refunded Amount"])).check
    assert any("partially refunded" in warning for warning in check.warnings)


def test_an_order_total_mapped_as_line_value_is_flagged(shopify) -> None:
    frame = _orders_frame(shopify)
    mapping = {"invoice_no": "Name", "invoice_date": "Created at", "customer_id": "Email",
               "quantity": "Lineitem quantity", "revenue": "Total"}  # fmt: skip
    check = ob.standardise(frame, mapping).check
    assert any("order total" in warning for warning in check.warnings)


def test_day_first_dates_are_read_without_losing_rows(shopify, baseline) -> None:
    frame = shopify.copy()
    created = pd.to_datetime(frame["Created at"].str[:19])
    frame["Created at"] = created.dt.strftime("%d/%m/%Y %H:%M")
    check = ob.standardise(frame).check
    assert check.rows_skipped == 0
    assert check.date_order == "day/month"
    assert check.first_order == baseline.check.first_order.floor("min")
    assert check.last_order == baseline.check.last_order.floor("min")


def test_ambiguous_dates_follow_the_currency_and_say_so() -> None:
    raw = pd.DataFrame({"Order": ["1", "2"], "Date": ["03/04/2024", "05/06/2024"],
                        "Email": ["a@x.com", "b@x.com"], "Qty": ["1", "1"],
                        "Price": ["£10.00", "£12.00"]})  # fmt: skip
    standardised = ob.standardise(raw, {"invoice_no": "Order", "invoice_date": "Date",
                                        "customer_id": "Email", "quantity": "Qty",
                                        "unit_price": "Price"})  # fmt: skip
    assert standardised.check.date_order == "day/month (assumed)"
    assert standardised.lines["invoice_date"].iloc[0] == pd.Timestamp("2024-04-03")
    assert any("either way" in warning for warning in standardised.check.warnings)
    flipped = ob.standardise(raw, standardised.mapping, dayfirst=False)
    assert flipped.lines["invoice_date"].iloc[0] == pd.Timestamp("2024-03-04")


@pytest.mark.parametrize(
    ("written", "expected"),
    [("Rs. 1,778", 1778.0), ("$6.35", 6.35), ("£1,234.50", 1234.5), ("1.234,50 €", 1234.5),
     ("6,35", 6.35), ("12,345,678", 12345678.0), ("(4.00)", -4.0), ("-4.00", -4.0),
     ("PKR 2,500.00", 2500.0), ("", None), ("n/a", None)],
)  # fmt: skip
def test_prices_written_as_text_are_parsed(written: str, expected: float | None) -> None:
    value = ob.parse_amounts(pd.Series([written, "1"])).iloc[0]
    if expected is None:
        assert np.isnan(value)
    else:
        assert value == pytest.approx(expected)


def test_rupee_prices_with_symbols_do_not_crash_and_set_the_currency(shopify) -> None:
    frame = shopify.copy()
    price = frame["Lineitem price"].astype(float) * 280
    frame["Lineitem price"] = price.map(lambda v: f"Rs. {v:,.2f}")
    frame["Currency"] = ""
    check = ob.standardise(frame).check
    assert check.rows_skipped == 0
    assert check.currency == "PKR"


def test_customers_with_only_a_phone_number_are_kept(shopify, baseline) -> None:
    frame = shopify.copy()
    first = frame["Email"] != ""
    emails = frame.loc[first, "Email"]
    digits = emails.str.extract(r"(\d+)")[0].astype(int)
    frame["Phone"] = ""
    frame.loc[first, "Phone"] = digits.map(lambda d: f"+44 7700 {d:06d}")
    blank = first & (frame.index % 2 == 0)
    frame.loc[blank, "Email"] = ""
    check = ob.standardise(frame).check
    assert check.rows_skipped == 0
    assert check.orders == baseline.check.orders


def test_email_case_and_spaces_do_not_split_a_customer(shopify, baseline) -> None:
    frame = shopify.copy()
    upper = frame.index % 3 == 0
    frame.loc[upper, "Email"] = " " + frame.loc[upper, "Email"].str.upper() + " "
    assert ob.standardise(frame).check.customers == baseline.check.customers


def test_order_numbers_starting_with_c_are_not_cancellations(shopify, baseline) -> None:
    frame = shopify.copy()
    frame["Name"] = "C" + frame["Name"].str.lstrip("#")
    check = ob.standardise(frame).check
    assert check.orders == baseline.check.orders
    assert check.gross_revenue == pytest.approx(baseline.check.gross_revenue)


def test_reference_style_credit_notes_still_count_as_cancellations() -> None:
    raw = pd.DataFrame(
        {
            "Invoice": ["100", "101", "C102", "103"],
            "InvoiceDate": ["2011-01-01"] * 4,
            "Customer ID": ["1"] * 4,
            "Quantity": ["2", "1", "-1", "1"],
            "Price": ["5", "5", "5", "5"],
        }
    )
    lines = ob.standardise(raw).lines
    assert lines.set_index("invoice_no")["is_cancellation"].to_dict() == {
        "100": False, "101": False, "C102": True, "103": False,
    }  # fmt: skip


def test_too_many_unusable_rows_fails_the_check(shopify) -> None:
    frame = shopify.copy()
    frame.loc[frame.index % 10 == 0, "Created at"] = "not a date"
    check = ob.standardise(frame).check
    assert check.skipped["date not readable"] == int((frame.index % 10 == 0).sum())
    assert check.lost_share > ob.LOSS_LIMIT
    assert not check.acceptable


@pytest.mark.parametrize(
    "encode",
    [
        pytest.param(lambda f: f.to_csv(index=False).encode("utf-16"), id="utf-16"),
        pytest.param(
            lambda f: f.to_csv(index=False, sep=";", decimal=",").encode("cp1252"),
            id="semicolon-cp1252",
        ),  # fmt: skip
        pytest.param(lambda f: f.to_csv(index=False, sep="\t").encode("utf-8-sig"), id="tab-bom"),
    ],
)
def test_spreadsheet_flavoured_csv_files_are_read(shopify, baseline, encode) -> None:
    frame = shopify.copy()
    frame["Lineitem price"] = frame["Lineitem price"].astype(float)
    loaded = ob.load_orders(encode(frame))
    assert list(loaded.columns) == list(shopify.columns)
    check = ob.standardise(loaded).check
    assert check.rows_skipped == 0
    assert check.gross_revenue == pytest.approx(baseline.check.gross_revenue)


def test_currency_does_not_change_risk_or_segments(shopify, bundle) -> None:
    """The same shop priced in rupees gets the same scores and segments, values x 280."""
    pounds = ob.standardise(shopify)
    frame = shopify.copy()
    frame["Lineitem price"] = (frame["Lineitem price"].astype(float) * 280).round(2).astype(str)
    for column in ("Refunded Amount", "Discount Amount"):
        frame[column] = frame[column].replace("", np.nan).astype(float) * 280
        frame[column] = frame[column].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    rupees = ob.standardise(frame, currency="PKR")
    a = ob.analyse(pounds.lines, bundle).customers
    b = ob.analyse(rupees.lines, bundle).customers
    assert np.corrcoef(a["p_churn"], b["p_churn"])[0, 1] > 0.999
    assert (a["segment"] == b["segment"]).mean() > 0.97
    ratio = b["expected_revenue_90d"].sum() / a["expected_revenue_90d"].sum()
    assert ratio == pytest.approx(280, rel=0.02)
