"""Tests for the hand-rolled BG/NBD and Gamma-Gamma models.

Owning a likelihood is only defensible if it is checked against ground truth, so the core
tests simulate customers from *known* parameters with the model's own generative story and
require the fit to recover them. A sign error or a dropped term in the likelihood shows up
here as a parameter that lands nowhere near the truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hub.models import clv_probabilistic as cp

TRUE_BGNBD = cp.BGNBDParams(r=0.8, alpha=40.0, a=0.6, b=2.5)
TRUE_GG = cp.GammaGammaParams(p=4.0, q=3.0, v=150.0)


def simulate_bgnbd(
    params: cp.BGNBDParams, n: int, T: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lam = rng.gamma(params.r, 1.0 / params.alpha, n)
    p = rng.beta(params.a, params.b, n)
    x = np.zeros(n)
    t_x = np.zeros(n)
    for i in range(n):
        clock = 0.0
        while True:
            clock += rng.exponential(1.0 / lam[i])
            if clock > T:
                break
            x[i] += 1
            t_x[i] = clock
            if rng.random() < p[i]:
                break
    return x, t_x, np.full(n, T)


def test_bgnbd_recovers_known_parameters_from_simulated_customers() -> None:
    x, t_x, T = simulate_bgnbd(TRUE_BGNBD, n=4000, T=365.0)
    fitted = cp.fit_bgnbd(x, t_x, T)

    # Population purchase rate r/alpha is the best-identified quantity; individual
    # parameters trade off against each other, so they get a looser tolerance.
    assert fitted.r / fitted.alpha == pytest.approx(TRUE_BGNBD.r / TRUE_BGNBD.alpha, rel=0.15)
    assert fitted.r == pytest.approx(TRUE_BGNBD.r, rel=0.3)
    assert fitted.a / (fitted.a + fitted.b) == pytest.approx(
        TRUE_BGNBD.a / (TRUE_BGNBD.a + TRUE_BGNBD.b), rel=0.3
    )


def test_gamma_gamma_recovers_known_parameters() -> None:
    rng = np.random.default_rng(1)
    n = 3000
    nu = rng.gamma(TRUE_GG.q, 1.0 / TRUE_GG.v, n)
    frequency = rng.integers(1, 12, n).astype(float)
    monetary = np.array(
        [rng.gamma(TRUE_GG.p, 1.0 / nu[i], int(frequency[i])).mean() for i in range(n)]
    )

    fitted = cp.fit_gamma_gamma(frequency, monetary)

    assert fitted.population_mean_value == pytest.approx(TRUE_GG.population_mean_value, rel=0.15)


def test_non_repeat_buyers_are_certainly_alive_and_recent_buyers_more_so_than_stale() -> None:
    alive = cp.probability_alive(TRUE_BGNBD, [0, 5, 5], [0, 300, 30], [365, 365, 365])

    assert alive[0] == 1.0
    # Same purchase count, but one bought last week and the other nearly a year ago.
    assert alive[1] > alive[2]


def test_expected_purchases_grow_with_horizon_and_with_frequency() -> None:
    short = cp.expected_purchases(TRUE_BGNBD, 30, [3], [300], [365])
    long = cp.expected_purchases(TRUE_BGNBD, 90, [3], [300], [365])
    frequent = cp.expected_purchases(TRUE_BGNBD, 90, [10], [300], [365])

    assert 0 < short[0] < long[0] < frequent[0]


def test_expected_purchases_match_simulation_in_the_holdout_window() -> None:
    """Simulate a calibration and a holdout period with one draw per customer and check the
    conditional expectation against what each customer actually went on to do."""
    rng = np.random.default_rng(3)
    n, T, horizon = 3000, 300.0, 90.0
    lam = rng.gamma(TRUE_BGNBD.r, 1.0 / TRUE_BGNBD.alpha, n)
    p = rng.beta(TRUE_BGNBD.a, TRUE_BGNBD.b, n)
    x = np.zeros(n)
    t_x = np.zeros(n)
    future = np.zeros(n)
    for i in range(n):
        clock, alive = 0.0, True
        while alive:
            clock += rng.exponential(1.0 / lam[i])
            if clock > T + horizon:
                break
            if clock <= T:
                x[i] += 1
                t_x[i] = clock
            else:
                future[i] += 1
            alive = rng.random() >= p[i]

    predicted = cp.expected_purchases(TRUE_BGNBD, horizon, x, t_x, np.full(n, T))
    assert predicted.mean() == pytest.approx(future.mean(), rel=0.1)

    silent = cp.probability_no_purchase(TRUE_BGNBD, horizon, x, t_x, np.full(n, T))
    assert silent.mean() == pytest.approx((future == 0).mean(), abs=0.03)


def test_probability_no_purchase_is_a_probability() -> None:
    silent = cp.probability_no_purchase(TRUE_BGNBD, 90, [0, 1, 20], [0, 10, 360], [365, 365, 365])

    assert ((silent > 0) & (silent < 1)).all()
    # A customer with twenty purchases, the last one five days ago, is the least likely to
    # go quiet; the lone customer who bought once a year ago is the most likely.
    assert silent[2] < silent[0]


def test_expected_order_value_shrinks_toward_the_population_mean() -> None:
    population = TRUE_GG.population_mean_value
    few = cp.expected_order_value(TRUE_GG, [1], [1000.0])[0]
    many = cp.expected_order_value(TRUE_GG, [50], [1000.0])[0]
    unknown = cp.expected_order_value(TRUE_GG, [0], [np.nan])[0]

    assert population < few < many < 1000.0
    assert unknown == pytest.approx(population)


def test_rfm_inputs_maps_snapshot_columns_and_guards_zero_age() -> None:
    snapshots = pd.DataFrame(
        {
            "frequency": [1, 4],
            "tenure_days": [0, 200],
            "recency_days": [0, 20],
            "monetary": [50.0, 80.0],
        }
    )

    inputs = cp.rfm_inputs(snapshots)

    assert list(inputs["x"]) == [0.0, 3.0]
    assert list(inputs["t_x"]) == [0.0, 180.0]
    assert inputs.loc[0, "T"] == 0.5


def test_fit_rejects_impossible_histories() -> None:
    with pytest.raises(ValueError, match="t_x <= T"):
        cp.fit_bgnbd([1], [400], [365])
    with pytest.raises(ValueError, match="at least ten"):
        cp.fit_gamma_gamma([1, 2], [10.0, 20.0])


def test_fit_probabilistic_clv_refuses_a_stack_of_snapshots() -> None:
    frame = pd.DataFrame(
        {"snapshot_date": pd.to_datetime(["2011-01-01", "2011-02-01"]), "frequency": [1, 1]}
    )
    with pytest.raises(ValueError, match="exactly one snapshot"):
        cp.fit_probabilistic_clv(frame)


def test_calibration_by_frequency_pools_the_tail() -> None:
    table = cp.calibration_by_frequency([1, 2, 3, 9], [1, 2, 3, 8], [0, 1, 9, 12], max_x=7)

    assert list(table["label"]) == ["0", "1", "7+"]
    assert table.loc[table["label"] == "7+", "customers"].item() == 2
