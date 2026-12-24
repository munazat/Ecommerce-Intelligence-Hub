"""Scoring on a net basis, and lapsed customers scored by the model that fits them.

Regression tests for two faults found by an external review: a customer whose £38,970 order was
cancelled three minutes later was valued as a £40k customer and recommended for a contact, and
customers silent for a year were given churn risks fit for active ones.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from hub.analytics.data import PROJECT_ROOT
from hub.decision import targeting
from hub.models.scoring import ScoringBundle, is_active, kept_share

SCORED = PROJECT_ROOT / "artifacts" / "scored_customers.parquet"


@pytest.fixture(scope="module")
def scored() -> pd.DataFrame:
    return pd.read_parquet(SCORED)


def test_kept_share_is_net_over_gross_clipped() -> None:
    frame = pd.DataFrame(
        {"net_revenue": [649.5, 100.0, -20.0, 0.0, 50.0], "gross_revenue": [39916.5, 100.0, 80.0,
                                                                              0.0, 40.0]}
    )  # fmt: skip
    assert kept_share(frame) == pytest.approx([649.5 / 39916.5, 1.0, 0.0, 0.0, 1.0])


def test_cancelled_order_customer_is_valued_on_what_they_kept(scored) -> None:
    row = scored.loc[scored["customer_id"] == 15098].iloc[0]
    assert row["net_revenue"] == pytest.approx(649.5)
    assert row["expected_spend_if_active"] < 100
    economics = targeting.expected_profit(
        [row["p_churn"]], [row["expected_spend_if_active"]], targeting.CampaignAssumptions()
    )
    assert economics["expected_profit"].iloc[0] < 0


def test_customers_who_kept_nothing_are_never_worth_a_contact(scored) -> None:
    nothing = scored.loc[scored["net_revenue"] <= 0]
    assert len(nothing)
    assert (nothing["expected_spend_if_active"] == 0).all()
    profit = targeting.expected_profit(
        nothing["p_churn"], nothing["expected_spend_if_active"], targeting.CampaignAssumptions()
    )["expected_profit"]
    assert (profit < 0).all()


def test_lapsed_customers_are_scored_by_bgnbd(scored) -> None:
    bundle = ScoringBundle.load()
    sample = scored.sample(400, random_state=3).reset_index(drop=True)
    rescored = bundle.score(sample)
    lapsed = rescored["customer_state"] == "lapsed"
    assert lapsed.any() and (~lapsed).any()
    bgnbd = bundle.probabilistic.score(sample)["p_churn_bgnbd"]
    assert np.allclose(rescored.loc[lapsed, "p_churn"], bgnbd[lapsed])
    lgbm = bundle.churn.predict_proba(sample)
    assert np.allclose(rescored.loc[~lapsed, "p_churn"], lgbm[~lapsed.to_numpy()])
    assert (rescored.loc[lapsed, "churn_source"] == "BG/NBD").all()


def test_is_active_falls_back_to_recency() -> None:
    frame = pd.DataFrame({"recency_days": [10, 90, 91, 400]})
    assert is_active(frame).tolist() == [True, True, False, False]


def test_held_out_evidence_supports_bgnbd_for_lapsed_customers() -> None:
    models = json.loads((PROJECT_ROOT / "reports" / "models.json").read_text(encoding="utf-8"))
    table = pd.DataFrame(models["churn"]["lapsed_calibration"]).set_index("recency")
    overall = table.loc["all lapsed"]
    assert overall["brier_bgnbd"] < overall["brier_lightgbm"]
    assert abs(overall["bgnbd"] - overall["actual"]) < abs(overall["lightgbm"] - overall["actual"])


def test_lapsed_customers_are_planned_at_their_own_save_rate() -> None:
    a = targeting.CampaignAssumptions()
    p, spend = np.array([0.8, 0.8]), np.array([500.0, 500.0])
    economics = targeting.expected_profit(p, spend, a, lapsed=np.array([False, True]))
    active, lapsed = economics["expected_saved_revenue"]
    assert active == pytest.approx(0.8 * a.save_rate * 500)
    assert lapsed == pytest.approx(0.8 * a.lapsed_save_rate * 500)


def test_list_break_even_is_where_profit_crosses_zero() -> None:
    rng = np.random.default_rng(0)
    p, spend = rng.uniform(0.2, 0.9, 300), rng.gamma(2.0, 200.0, 300)
    a = targeting.CampaignAssumptions()
    chosen = targeting.expected_profit(p, spend, a)["expected_profit"].to_numpy() > 0
    rate = targeting.list_break_even_save_rate(p, spend, a, chosen)
    at_break_even = targeting.CampaignAssumptions(**{**a.as_dict(), "save_rate": rate})
    profit = targeting.expected_profit(p, spend, at_break_even)["expected_profit"][chosen].sum()
    assert profit == pytest.approx(0.0, abs=1e-6)
    assert rate < a.save_rate
    assert targeting.list_break_even_save_rate(p, spend, a, np.zeros(300, bool)) == np.inf


def test_save_rate_scenarios_split_active_and_lapsed(scored) -> None:
    table = targeting.save_rate_scenarios(scored, targeting.CampaignAssumptions()).set_index(
        "customers"
    )
    assert (
        table.loc["all", "scored"] == table.loc["active", "scored"] + table.loc["lapsed", "scored"]
    )
    for state in ("active", "lapsed"):
        profits = table.loc[state, ["profit_at_5%", "profit_at_10%", "profit_at_15%"]].to_numpy()
        assert (np.diff(profits) >= 0).all()
