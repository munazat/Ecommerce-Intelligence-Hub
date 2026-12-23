"""The report runners, exercised end to end on committed artifacts or synthetic inputs.

The runners are what produce every number a client sees, so they are tested as programs:
given inputs, they must write well-formed outputs whose numbers agree with each other.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from hub.dashboard import artifacts as dash
from hub.decision import report as decision_report
from hub.models.forecast_report import choose_model


@pytest.fixture(scope="module")
def decision_output(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("decision")
    scored = decision_report.load_scored().sample(800, random_state=3)
    scored_path = tmp / "scored.parquet"
    scored.to_parquet(scored_path)
    output = decision_report.run(budget=1_000, scored_path=scored_path, reports_dir=tmp)
    return tmp, scored, output


def test_decision_runner_writes_consistent_outputs(decision_output):
    tmp, scored, output = decision_output
    on_disk = json.loads((tmp / "decision.json").read_text(encoding="utf-8"))
    assert on_disk["budget_plan"]["contacted"] == output["budget_plan"]["contacted"]
    assert on_disk["scored_customers"] == len(scored)

    plan = on_disk["budget_plan"]
    assert plan["cash_cost"] <= 1_000 + 1e-6
    targets = pd.read_csv(tmp / "target_list.csv")
    assert len(targets) == plan["contacted"]
    assert set(targets["customer_id"]) <= set(scored["customer_id"])

    policies = {row["policy"]: row for row in on_disk["policies"]}
    best = policies["Expected profit > 0 (optimal)"]["expected_profit"]
    assert all(best >= row["expected_profit"] - 1e-6 for row in policies.values())
    for name in ("decision_profit_curve", "decision_sensitivity", "decision_uplift_qini"):
        assert (tmp / "figures" / f"{name}.png").stat().st_size > 0


def test_decision_runner_labels_the_simulation(decision_output):
    _, _, output = decision_output
    assert output["uplift_simulation"]["label"].startswith("SIMULATED")
    assert isinstance(output["experiment"]["verdict"], str)


def _board(rows):
    return pd.DataFrame(rows, columns=["model", "label", "mase", "coverage_80"])


def test_forecast_rule_prefers_lowest_mase_with_adequate_coverage():
    board = _board(
        [
            ("seasonal_naive", "Seasonal naive", 1.20, 0.75),
            ("ets", "ETS", 1.00, 0.50),  # most accurate but intervals too narrow
            ("harmonic_regression", "Harmonic regression", 1.08, 0.90),
        ]
    )
    model, reason = choose_model(board)
    assert model == "harmonic_regression"
    assert "10.0% below" in reason


def test_forecast_rule_keeps_the_baseline_when_nothing_beats_it():
    board = _board([("seasonal_naive", "Seasonal naive", 1.0, 0.8), ("ets", "ETS", 1.3, 0.9)])
    assert choose_model(board)[0] == "seasonal_naive"
    board = _board([("seasonal_naive", "Seasonal naive", 1.0, 0.4), ("ets", "ETS", 0.9, 0.5)])
    model, reason = choose_model(board)
    assert model == "seasonal_naive"
    assert "coverage" in reason


@pytest.fixture
def synthetic_orders():
    rng = np.random.default_rng(0)
    months = pd.date_range("2010-01-01", "2010-12-01", freq="MS")
    rows = []
    for customer in range(60):
        country = "United Kingdom" if customer % 3 else "France"
        start = int(rng.integers(0, 6))
        for month in months[start::2]:
            rows.append((f"{customer}-{month:%m}", month + pd.Timedelta(days=3), customer, country))
    frame = pd.DataFrame(rows, columns=["invoice_no", "invoice_date", "customer_id", "country"])
    frame["customer_id"] = frame["customer_id"].astype("Int64")
    frame["is_cancellation"] = False
    frame["is_adjustment"] = False
    frame["net_revenue"] = 100.0
    frame["gross_revenue"] = 100.0
    return frame


def test_cohort_aggregate_covers_three_markets(synthetic_orders):
    long = dash.cohort_long(synthetic_orders)
    assert set(long["market"]) == {"All", "United Kingdom", "International"}
    retention = long.loc[(long["metric"] == "retention") & (long["months_since"] == 0)]
    assert np.allclose(retention["value"], 1.0)
    assert long["value"].notna().all()


def test_customer_orders_and_products_aggregates(synthetic_orders):
    orders = dash.customer_orders(synthetic_orders)
    assert len(orders) == len(synthetic_orders)
    assert not orders["is_reversal"].any()
    assert orders["customer_id"].is_monotonic_increasing

    lines = synthetic_orders.assign(
        stock_code=np.where(synthetic_orders["customer_id"] % 2 == 0, "A", "B"),
        description=np.where(synthetic_orders["customer_id"] % 2 == 0, "Lamp", "Mug"),
        is_product=True,
        revenue=10.0,
        quantity=2,
    )
    products = dash.products_monthly(lines, top=1)
    assert products["stock_code"].nunique() == 1
    assert {"month", "country", "revenue", "units", "description"} <= set(products.columns)
