"""Tests for next-best-product recommendations."""

from __future__ import annotations

import pandas as pd
import pytest

from hub.models import recommend as rec


def _history(pairs):
    return pd.DataFrame(
        {
            "customer_id": [c for c, _ in pairs],
            "stock_code": [p for _, p in pairs],
            "invoice_date": pd.Timestamp("2011-01-01"),
        }
    )


@pytest.fixture
def basket_world(monkeypatch):
    monkeypatch.setattr(rec, "MIN_BUYERS", 1)
    # Lamps sell with shades, mugs with saucers; everyone buys bags.
    pairs = []
    for c in range(20):
        pairs += [(c, "LAMP"), (c, "SHADE"), (c, "BAG")]
    for c in range(20, 40):
        pairs += [(c, "MUG"), (c, "SAUCER"), (c, "BAG")]
    pairs += [(100, "LAMP"), (101, "MUG")]
    return _history(pairs)


def test_recommends_the_co_purchased_product(basket_world):
    model = rec.fit(basket_world)
    recs = rec.recommend(model, basket_world, [100, 101], k=1)
    assert recs[100] == ["SHADE"]
    assert recs[101] == ["SAUCER"]


def test_never_recommends_what_the_customer_already_has(basket_world):
    model = rec.fit(basket_world)
    recs = rec.recommend(model, basket_world, list(range(40)), k=3)
    owned = basket_world.groupby("customer_id")["stock_code"].agg(set)
    assert all(not set(codes) & owned[c] for c, codes in recs.items())


def test_popularity_baseline_and_unknown_customers(basket_world):
    model = rec.fit(basket_world)
    assert rec.popular(model, basket_world, [100], k=1)[100] == ["BAG"]
    # a customer with no learnable history still gets the popular fallback
    fallback = rec.recommend(model, basket_world, [999], k=2)[999]
    assert fallback[0] == "BAG"
    assert len(fallback) == 2


def test_purchases_keep_first_date_of_ordinary_product_lines():
    lines = pd.DataFrame(
        {
            "customer_id": pd.array([1, 1, 1, None], dtype="Int64"),
            "stock_code": ["A", "A", "POST", "A"],
            "invoice_date": pd.to_datetime(
                ["2011-02-01", "2011-01-01", "2011-01-05", "2011-01-01"]
            ),
            "is_product": [True, True, False, True],
            "is_cancellation": [False, False, False, False],
            "is_adjustment": [False] * 4,
            "quantity": [1, 2, 1, 1],
        }
    )
    out = rec.purchases(lines)
    assert len(out) == 1
    assert out.iloc[0]["invoice_date"] == pd.Timestamp("2011-01-01")


def test_evaluate_scores_both_models(basket_world, monkeypatch):
    later = _history([(100, "SHADE"), (101, "SAUCER")]).assign(
        invoice_date=pd.Timestamp("2011-03-01")
    )
    first = pd.concat([basket_world, later], ignore_index=True)
    report = rec.evaluate(first, pd.Timestamp("2011-02-01"), k=1)
    assert report["customers_evaluated"] == 2
    assert report["models"]["Item-item co-purchase"]["hit_rate"] == 1.0
    assert report["models"]["Most popular"]["hit_rate"] == 0.0
