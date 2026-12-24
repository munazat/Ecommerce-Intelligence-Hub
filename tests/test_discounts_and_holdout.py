"""Discount Leak Check, hold-out groups and reading a test's result."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hub import onboarding
from hub.decision import discounts, holdout


def _shopify(rows: list[dict]) -> pd.DataFrame:
    columns = ["Name", "Email", "Created at", "Lineitem quantity", "Lineitem price",
               "Lineitem discount", "Discount Code", "Discount Amount",
               "Financial Status"]  # fmt: skip
    return pd.DataFrame(rows, columns=columns).fillna("").astype(str)


def _order(name, email, date, price, *, code="", amount="", lines=1, line_discount="0"):
    first = {"Name": name, "Email": email, "Created at": date, "Lineitem quantity": "1",
             "Lineitem price": price, "Lineitem discount": line_discount, "Discount Code": code,
             "Discount Amount": amount, "Financial Status": "paid"}  # fmt: skip
    rest = [{"Name": name, "Lineitem quantity": "1", "Lineitem price": price,
             "Lineitem discount": "0"} for _ in range(lines - 1)]  # fmt: skip
    return [first, *rest]


# --------------------------------------------------------------------------------------
# Reading discounts
# --------------------------------------------------------------------------------------


def test_order_discount_is_taken_off_revenue_once():
    raw = _shopify(_order("#1", "a@x.com", "2024-01-05", "50.00", code="SAVE10",
                          amount="10.00", lines=2))  # fmt: skip
    std = onboarding.standardise(raw)
    assert std.lines["revenue"].sum() == pytest.approx(90.0)
    assert std.check.gross_revenue == pytest.approx(90.0)
    assert "less order discounts" in std.check.revenue_basis
    assert std.orders["discount_amount"].tolist() == [10.0]
    assert std.orders["discount_code"].tolist() == ["SAVE10"]
    assert std.has_discounts
    discount_line = std.lines.loc[std.lines["stock_code"] == onboarding.DISCOUNT_STOCK_CODE]
    assert len(discount_line) == 1
    assert not discount_line["is_product"].any()


def test_discount_already_on_the_lines_is_not_taken_twice():
    raw = _shopify(_order("#1", "a@x.com", "2024-01-05", "50.00", code="SAVE10",
                          amount="10.00", line_discount="10.00"))  # fmt: skip
    std = onboarding.standardise(raw)
    assert std.lines["revenue"].sum() == pytest.approx(40.0)
    assert std.orders["discount_amount"].tolist() == [10.0]


def test_refunded_discounted_order_nets_to_zero():
    rows = _order("#1", "a@x.com", "2024-01-05", "50.00", code="SAVE10", amount="10.00")
    rows[0]["Financial Status"] = "refunded"
    std = onboarding.standardise(_shopify(rows + _order("#2", "b@x.com", "2024-01-06", "20")))
    assert std.lines["revenue"].sum() == pytest.approx(20.0)


def test_file_without_discounts_reports_none():
    std = onboarding.standardise(_shopify(_order("#1", "a@x.com", "2024-01-05", "50.00")))
    assert not std.has_discounts
    assert discounts.leak_check(std.orders) is None


# --------------------------------------------------------------------------------------
# Leak check
# --------------------------------------------------------------------------------------


def _orders(rows):
    frame = pd.DataFrame(
        rows,
        columns=[
            "customer_id",
            "invoice_date",
            "order_value",
            "discount_amount",
            "discount_code",
        ],  # fmt: skip
    )
    frame["invoice_date"] = pd.to_datetime(frame["invoice_date"])
    frame["invoice_no"] = [f"#{i}" for i in range(len(frame))]
    return frame


def test_leak_check_groups_discounts_by_what_came_before():
    orders = _orders([
        (1, "2024-01-01", 100, 10, "WELCOME"),   # first order
        (1, "2024-01-20", 100, 0, None),          # full price
        (1, "2024-02-10", 90, 10, "SPRING"),      # already buying, paid full price before
        (2, "2024-01-01", 100, 0, None),
        (2, "2024-08-01", 80, 20, "SPRING"),      # came back after 7 months
    ])  # fmt: skip
    result = discounts.leak_check(orders)
    assert result.discounted_orders == 3
    assert result.discount_total == pytest.approx(40)
    assert result.leak == pytest.approx(10)
    assert result.leak_full_price_buyers == pytest.approx(10)
    groups = result.by_group["discount"].to_dict()
    assert groups == {"first order": 10, "already buying": 10, "came back": 20}
    assert result.by_code.loc["SPRING", "already_buying_share"] == pytest.approx(1 / 3)
    assert result.by_code.loc["WELCOME", "first_order_share"] == 1.0
    text = " ".join(discounts.summary(result, lambda v: f"£{v:,.0f}"))
    assert "£10 (25% of all discounts)" in text
    assert "not what they caused" in text


# --------------------------------------------------------------------------------------
# Hold-out groups
# --------------------------------------------------------------------------------------


def _list(n=1000):
    return pd.DataFrame({
        "customer_key": [f"c{i}@x.com" for i in range(n)],
        "customer_state": np.where(np.arange(n) % 4 == 0, "lapsed", "active"),
    })  # fmt: skip


def test_groups_are_exact_stratified_and_reproducible():
    customers = _list()
    first = holdout.assign_groups(customers, hold_out_share=0.2, test_id=4242,
                                  list_date="2024-03-01")  # fmt: skip
    assert (first["group"] == holdout.HOLD_OUT).sum() == 200
    by_state = first.groupby("customer_state")["group"].apply(lambda g: (g == "hold out").mean())
    assert by_state.to_dict() == {"active": 0.2, "lapsed": 0.2}
    shuffled = customers.sample(frac=1, random_state=3)
    again = holdout.assign_groups(shuffled, hold_out_share=0.2, test_id=4242)
    assert again.set_index("customer_key")["group"].equals(
        first.set_index("customer_key")["group"].loc[again["customer_key"]]
    )
    assert first["test_id"].unique().tolist() == [4242]
    other = holdout.assign_groups(customers, hold_out_share=0.2, test_id=7)
    assert not other["group"].equals(first["group"])


def test_hold_out_share_must_be_a_fraction():
    with pytest.raises(ValueError, match="between 0 and 1"):
        holdout.assign_groups(_list(10), hold_out_share=1.0)


def _later_orders(contact_list, rate_contact, rate_hold, seed=0, value=100.0):
    rng = np.random.default_rng(seed)
    rate = np.where(contact_list["group"] == holdout.CONTACT, rate_contact, rate_hold)
    bought = contact_list.loc[rng.random(len(contact_list)) < rate, "customer_key"]
    return pd.DataFrame({
        "customer_key": bought.to_numpy(),
        "invoice_date": pd.Timestamp("2024-03-10"),
        "order_value": value,
        "discount_amount": 0.0,
    })  # fmt: skip


def test_reading_a_clear_win():
    plan = holdout.assign_groups(_list(4000), hold_out_share=0.5, test_id=1,
                                 list_date="2024-03-01")  # fmt: skip
    later = _later_orders(plan, 0.30, 0.10)
    result = holdout.read_result(plan, later, margin=0.4, contact_cost=1.0)
    assert result.verdict == "made money"
    assert result.extra_buy_rate == pytest.approx(0.20, abs=0.03)
    assert result.p_value < 0.001
    # 2,000 contacted x 0.2 extra buyers x £100 x 40% margin - £2,000 contact costs = £14k.
    assert result.extra_profit == pytest.approx(14_000, rel=0.2)
    assert result.extra_profit_ci[0] > 0


def test_reading_no_effect_says_not_clear_and_sizes_the_test():
    plan = holdout.assign_groups(_list(400), hold_out_share=0.5, test_id=2,
                                 list_date="2024-03-01")  # fmt: skip
    later = _later_orders(plan, 0.12, 0.10, seed=5)
    result = holdout.read_result(plan, later, margin=0.4, contact_cost=0.1)
    assert result.verdict == "not clear yet"
    lines = holdout.explain(result, lambda v: f"£{v:,.0f}")
    assert any("chance could explain" in line for line in lines)


def test_voucher_cost_is_assumed_when_export_has_no_discounts():
    plan = holdout.assign_groups(_list(2000), hold_out_share=0.5, test_id=3,
                                 list_date="2024-03-01")  # fmt: skip
    later = _later_orders(plan, 0.2, 0.2).drop(columns="discount_amount")
    result = holdout.read_result(plan, later, margin=0.4, contact_cost=0.0, voucher_value=0.1)
    assert result.discounts_assumed
    assert result.extra_profit < 0
    assert any("assumed" in note for note in result.notes)


def test_orders_outside_the_window_and_strangers_are_ignored():
    plan = holdout.assign_groups(_list(100), hold_out_share=0.5, test_id=4,
                                 list_date="2024-03-01")  # fmt: skip
    later = pd.DataFrame({
        "customer_key": [plan["customer_key"].iloc[0], "stranger@x.com"],
        "invoice_date": pd.to_datetime(["2024-05-01", "2024-03-05"]),
        "order_value": [100.0, 100.0],
    })  # fmt: skip
    result = holdout.read_result(plan, later, margin=0.4, contact_cost=0.0)
    assert result.contact.orders + result.hold_out.orders == 0
    assert result.contact.customers + result.hold_out.customers == 100


def test_list_without_groups_is_refused():
    with pytest.raises(ValueError, match="not set up as a test"):
        holdout.read_result(_list(10), pd.DataFrame(), margin=0.4, contact_cost=1)
