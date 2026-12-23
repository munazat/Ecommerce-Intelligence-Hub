"""Tests for the decision layer: expected profit, targeting policies, budgets and experiments.

The economics are checked on single customers whose expected profit can be worked out by
hand, because a sign error in a subsidy term would still produce a plausible-looking profit
curve -- just one that recommends the wrong people.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hub.decision import experiments, targeting

A = targeting.CampaignAssumptions(
    margin=0.4, discount=0.1, contact_cost=3.0, save_rate=0.2, redemption_rate=0.5
)


def test_expected_profit_matches_a_hand_calculation() -> None:
    economics = targeting.expected_profit(np.array([0.6]), np.array([1000.0]), A)
    row = economics.iloc[0]

    # Saved: 0.6 * 0.2 * 1000 * (0.4 - 0.1) = 36. Subsidy: 0.4 * 0.5 * 1000 * 0.1 = 20.
    assert row["saved_margin"] == pytest.approx(36.0)
    assert row["subsidy_cost"] == pytest.approx(20.0)
    assert row["expected_profit"] == pytest.approx(36.0 - 20.0 - 3.0)
    # Cash: contact + vouchers redeemed by saved (0.12) and by would-be buyers (0.2) customers.
    assert row["cash_cost"] == pytest.approx(3.0 + (0.12 + 0.2) * 1000 * 0.1)


def test_low_value_and_loyal_customers_are_not_worth_contacting() -> None:
    economics = targeting.expected_profit(np.array([0.6, 0.05]), np.array([20.0, 1000.0]), A)
    assert (economics["expected_profit"] < 0).all()


def test_assumptions_are_validated() -> None:
    with pytest.raises(ValueError, match="save_rate"):
        targeting.CampaignAssumptions(save_rate=1.5)
    with pytest.raises(ValueError, match="discount"):
        targeting.CampaignAssumptions(margin=0.1, discount=0.2)
    with pytest.raises(ValueError, match="contact_cost"):
        targeting.CampaignAssumptions(contact_cost=-1)


def _population(n: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.beta(2, 3, n), rng.lognormal(6, 1, n)


def test_optimal_policy_beats_every_rule_of_thumb() -> None:
    p, spend = _population()
    policies = targeting.compare_policies(p, spend, A).set_index("policy")

    optimal = policies.loc["Expected profit > 0 (optimal)", "expected_profit"]
    assert (optimal >= policies["expected_profit"] - 1e-9).all()


def test_profit_curve_peaks_where_profit_turns_negative() -> None:
    p, spend = _population()
    profit = targeting.expected_profit(p, spend, A)["expected_profit"].to_numpy()
    curve = targeting.profit_curve(profit, np.argsort(-profit))

    assert curve["contacted"].iloc[curve["cumulative_profit"].idxmax()] == int((profit > 0).sum())


def test_budget_allocation_respects_the_budget_and_prefers_efficient_contacts() -> None:
    p, spend = _population()
    plan = targeting.allocate_budget(p, spend, A, budget=2_000)
    selected = plan.loc[plan["selected"]]

    assert selected["cash_cost"].sum() <= 2_000 + 1e-9
    assert (selected["expected_profit"] > 0).all()
    unselected_positive = plan.loc[~plan["selected"] & (plan["expected_profit"] > 0)]
    if len(unselected_positive):
        assert (
            selected["profit_per_pound"].min()
            >= unselected_positive["profit_per_pound"].max() - 1e-9
        )


def test_a_bigger_budget_never_returns_less() -> None:
    p, spend = _population()
    small = targeting.allocate_budget(p, spend, A, budget=500)
    large = targeting.allocate_budget(p, spend, A, budget=5_000)

    assert large["running_profit"].max() >= small["running_profit"].max()


def test_zero_budget_contacts_nobody_and_negative_budget_is_rejected() -> None:
    p, spend = _population(50)
    assert not targeting.allocate_budget(p, spend, A, budget=0)["selected"].any()
    with pytest.raises(ValueError, match="budget"):
        targeting.allocate_budget(p, spend, A, budget=-1)


def test_sensitivity_profit_rises_with_the_save_rate() -> None:
    p, spend = _population()
    table = targeting.sensitivity(p, spend, A, save_rates=(0.05, 0.1, 0.2), discounts=(0.1,))

    assert table["expected_profit"].is_monotonic_increasing
    assert table["contacted"].is_monotonic_increasing


def test_break_even_save_rate_makes_expected_profit_zero() -> None:
    rate = targeting.break_even_save_rate(0.6, 1000.0, A)
    at_break_even = targeting.CampaignAssumptions(**{**A.as_dict(), "save_rate": min(rate, 1.0)})

    profit = targeting.expected_profit(np.array([0.6]), np.array([1000.0]), at_break_even)
    assert profit["expected_profit"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert targeting.break_even_save_rate(0.0, 1000.0, A) == float("inf")


def test_sample_size_matches_the_textbook_case_and_shrinks_with_effect() -> None:
    # 50% -> 55% at alpha 0.05 and 80% power: the pooled two-proportion formula gives
    # (1.96 * 0.7062 + 0.8416 * 0.7053)^2 / 0.05^2 = 1,565 per arm.
    assert experiments.sample_size(0.50, 0.05) == pytest.approx(1565, abs=3)
    assert experiments.sample_size(0.50, 0.10) < experiments.sample_size(0.50, 0.05)
    # An unequal split costs control-arm customers... but fewer than the treated arm gains.
    assert experiments.sample_size(0.50, 0.05, ratio=4) < experiments.sample_size(0.50, 0.05)


def test_minimum_detectable_uplift_inverts_sample_size() -> None:
    n = experiments.sample_size(0.4, 0.06)
    assert experiments.minimum_detectable_uplift(0.4, n) == pytest.approx(0.06, abs=0.002)


def test_sample_size_rejects_impossible_rates() -> None:
    with pytest.raises(ValueError):
        experiments.sample_size(0.0, 0.05)
    with pytest.raises(ValueError):
        experiments.sample_size(0.98, 0.05)


def _scored(n: int = 4000, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "p_churn": rng.beta(2, 2, n),
            "recency_days": rng.integers(1, 400, n),
            "frequency": rng.integers(1, 30, n),
            "monetary": rng.lognormal(5, 1, n),
            "tenure_days": rng.integers(30, 700, n),
        }
    )


def test_true_uplift_peaks_on_the_fence_and_vanishes_at_the_extremes() -> None:
    uplift = experiments.true_uplift(np.array([0.02, 0.5, 0.98]), np.array([10, 10, 10]))
    assert uplift[1] > 10 * max(uplift[0], uplift[2])


def test_simulated_campaign_is_randomised_and_labelled() -> None:
    campaign = experiments.simulate_campaign(_scored())

    assert campaign.frame["treated"].mean() == pytest.approx(0.5, abs=0.03)
    assert "SIMULATED" in campaign.label


def test_uplift_model_recovers_more_true_uplift_than_churn_risk() -> None:
    result = experiments.uplift_comparison(experiments.simulate_campaign(_scored()))
    captured = result["true_uplift_in_top_30pct"]

    assert captured["True uplift (oracle)"] >= captured["T-learner uplift"]
    assert captured["T-learner uplift"] > captured["Churn risk (highest first)"]
    assert result["estimate_true_correlation"] > 0.2


def test_qini_curve_of_a_random_ranking_ends_at_the_average_effect() -> None:
    rng = np.random.default_rng(0)
    treated = rng.random(5000) < 0.5
    outcome = rng.random(5000) < np.where(treated, 0.6, 0.5)
    curve = experiments.qini_curve(treated, outcome, rng.random(5000))

    assert curve["incremental_buyers"].iloc[-1] == pytest.approx(500, rel=0.25)
