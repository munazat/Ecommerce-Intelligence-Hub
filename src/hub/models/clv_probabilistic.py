"""BG/NBD and Gamma-Gamma: the probabilistic CLV baseline every ML model has to beat.

Implemented directly on scipy rather than through ``lifetimes``. That package is no longer
maintained and does not import against pandas 3, and the two likelihoods are short enough
that owning them is cheaper than pinning the whole stack to an abandoned dependency. Both
are checked in ``tests/test_clv_probabilistic.py`` by simulating customers from known
parameters and requiring the fit to recover them.

The models, in one paragraph each:

* **BG/NBD** (Fader, Hardie & Lee, 2005). While alive, a customer buys at Poisson rate
  ``lambda``; after every purchase they drop out with probability ``p``. Across customers
  ``lambda ~ Gamma(r, alpha)`` and ``p ~ Beta(a, b)``. Only three numbers per customer are
  needed -- repeat purchases ``x``, time of last purchase ``t_x`` and age ``T`` -- which is
  exactly what the point-in-time snapshot table already holds.
* **Gamma-Gamma** (Fader & Hardie, 2013). Each customer's order values scatter around a
  personal mean, and those means vary across customers. The posterior mean shrinks a
  customer with two orders toward the population much harder than one with forty.

Time is measured in **days** throughout, so a 90-day horizon needs no unit conversion and the
parameters read directly: ``r / alpha`` is the population mean purchase rate per day.

The churn probability. In BG/NBD a customer can only drop out *immediately after a purchase*,
so a customer who makes no purchase in the window cannot also drop out during it. That makes
the probability of zero purchases in the next ``t`` days closed-form::

    P(X(t) = 0) = (1 - P(alive)) + P(alive) * ((alpha + T) / (alpha + T + t)) ** (r + x)

which is the quantity directly comparable to the ``churned`` label, row for row, with the
LightGBM classifier on the same held-out snapshots.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import optimize, special

HORIZON_DAYS = 90


@dataclass(frozen=True)
class BGNBDParams:
    r: float
    alpha: float
    a: float
    b: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class GammaGammaParams:
    p: float
    q: float
    v: float

    @property
    def population_mean_value(self) -> float:
        """Expected order value of a customer about whom nothing is known yet."""
        return self.p * self.v / (self.q - 1.0) if self.q > 1.0 else float("nan")

    def as_dict(self) -> dict[str, float]:
        return {**asdict(self), "population_mean_value": self.population_mean_value}


def rfm_inputs(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Map snapshot rows onto the (x, t_x, T, m) inputs the two models expect.

    * ``x``  -- repeat purchases: purchase occasions minus the first one.
    * ``t_x`` -- days from first to last invoice.
    * ``T``  -- days from first invoice to the snapshot (the customer's observed age).
    * ``m``  -- mean gross value per purchase occasion.

    ``first_invoice_date`` and ``last_invoice_date`` include refund invoices. Fewer than 2% of
    active customers have a refund as their first or last event, and moving the end of the
    window by a few days changes ``t_x`` by a rounding error at the scale of a 700-day
    history, so the snapshot columns are used as-is rather than rebuilt from line level.
    """
    frequency = snapshots["frequency"].to_numpy(dtype=float)
    out = pd.DataFrame(
        {
            "x": np.clip(frequency - 1.0, 0.0, None),
            "t_x": np.clip(
                snapshots["tenure_days"].to_numpy(dtype=float)
                - snapshots["recency_days"].to_numpy(dtype=float),
                0.0,
                None,
            ),
            "T": snapshots["tenure_days"].to_numpy(dtype=float),
            "m": snapshots["monetary"].to_numpy(dtype=float),
        },
        index=snapshots.index,
    )
    # A customer observed on the day of their first purchase has age zero, which both
    # likelihoods treat as a division by zero. Half a day is below the resolution of the data.
    out["T"] = np.maximum(out["T"], 0.5)
    out["t_x"] = np.minimum(out["t_x"], out["T"])
    return out


# --------------------------------------------------------------------------------------
# BG/NBD
# --------------------------------------------------------------------------------------


def _bgnbd_log_likelihood(
    params: np.ndarray, x: np.ndarray, t_x: np.ndarray, T: np.ndarray
) -> np.ndarray:
    r, alpha, a, b = params
    ln_a1 = (
        special.gammaln(r + x)
        - special.gammaln(r)
        + r * np.log(alpha)
        + special.betaln(a, b + x)
        - special.betaln(a, b)
    )
    term_alive = -(r + x) * np.log(alpha + T)
    # The dropout term exists only for repeat buyers: a customer with no repeat purchase has
    # had no opportunity to drop out under the model's own story.
    with np.errstate(divide="ignore"):
        term_dead = np.where(
            x > 0,
            np.log(np.where(x > 0, a, 1.0))
            - np.log(b + np.maximum(x, 1.0) - 1.0)
            - (r + x) * np.log(alpha + t_x),
            -np.inf,
        )
    return ln_a1 + np.logaddexp(term_alive, term_dead)


def fit_bgnbd(x: ArrayLike, t_x: ArrayLike, T: ArrayLike, *, penalizer: float = 0.0) -> BGNBDParams:
    """Maximum-likelihood fit, optimised on log-parameters so every one stays positive.

    ``penalizer`` adds an L2 penalty on the parameters themselves. Zero by default: with a few
    thousand customers the likelihood is well-identified, and a penalty only matters on the
    tiny samples the tests use to check edge cases.
    """
    x_arr = np.asarray(x, dtype=float)
    t_arr = np.asarray(t_x, dtype=float)
    T_arr = np.asarray(T, dtype=float)
    if not (x_arr.size == t_arr.size == T_arr.size) or x_arr.size == 0:
        raise ValueError("x, t_x and T must be non-empty and of equal length.")
    if (t_arr > T_arr + 1e-9).any() or (x_arr < 0).any():
        raise ValueError("Require 0 <= t_x <= T and x >= 0 for every customer.")

    def objective(log_params: np.ndarray) -> float:
        params = np.exp(log_params)
        ll = _bgnbd_log_likelihood(params, x_arr, t_arr, T_arr).sum()
        return -(ll / x_arr.size) + penalizer * float(np.sum(params**2))

    start = np.log([1.0, max(float(T_arr.mean()), 1.0), 1.0, 1.0])
    result = optimize.minimize(objective, start, method="Nelder-Mead", options={"maxiter": 4000})
    result = optimize.minimize(objective, result.x, method="L-BFGS-B")
    r, alpha, a, b = np.exp(result.x)
    return BGNBDParams(r=float(r), alpha=float(alpha), a=float(a), b=float(b))


def probability_alive(
    params: BGNBDParams, x: ArrayLike, t_x: ArrayLike, T: ArrayLike
) -> np.ndarray:
    """P(customer has not dropped out by T | history). Exactly 1 for non-repeat buyers."""
    r, alpha, a, b = params.r, params.alpha, params.a, params.b
    x_arr = np.asarray(x, dtype=float)
    t_arr = np.asarray(t_x, dtype=float)
    T_arr = np.asarray(T, dtype=float)
    log_ratio = (r + x_arr) * (np.log(alpha + T_arr) - np.log(alpha + t_arr))
    odds = (a / (b + np.maximum(x_arr, 1.0) - 1.0)) * np.exp(log_ratio)
    return np.where(x_arr > 0, 1.0 / (1.0 + odds), 1.0)


def expected_purchases(
    params: BGNBDParams, t: float, x: ArrayLike, t_x: ArrayLike, T: ArrayLike
) -> np.ndarray:
    """E[purchases in (T, T + t] | x, t_x, T] -- the conditional expectation, eq. 10 of FHL."""
    r, alpha, a, b = params.r, params.alpha, params.a, params.b
    x_arr = np.asarray(x, dtype=float)
    t_arr = np.asarray(t_x, dtype=float)
    T_arr = np.asarray(T, dtype=float)

    z = t / (alpha + T_arr + t)
    hyp = special.hyp2f1(r + x_arr, b + x_arr, a + b + x_arr - 1.0, z)
    numerator = (
        (a + b + x_arr - 1.0)
        / (a - 1.0)
        * (1.0 - ((alpha + T_arr) / (alpha + T_arr + t)) ** (r + x_arr) * hyp)
    )
    log_ratio = (r + x_arr) * (np.log(alpha + T_arr) - np.log(alpha + t_arr))
    denominator = 1.0 + np.where(
        x_arr > 0, a / (b + np.maximum(x_arr, 1.0) - 1.0) * np.exp(log_ratio), 0.0
    )
    return numerator / denominator


def probability_no_purchase(
    params: BGNBDParams, t: float, x: ArrayLike, t_x: ArrayLike, T: ArrayLike
) -> np.ndarray:
    """P(zero purchases in the next ``t`` days) -- BG/NBD's answer to the churn label."""
    x_arr = np.asarray(x, dtype=float)
    T_arr = np.asarray(T, dtype=float)
    alive = probability_alive(params, x_arr, t_x, T_arr)
    silent_if_alive = ((params.alpha + T_arr) / (params.alpha + T_arr + t)) ** (params.r + x_arr)
    return (1.0 - alive) + alive * silent_if_alive


# --------------------------------------------------------------------------------------
# Gamma-Gamma
# --------------------------------------------------------------------------------------


def _gamma_gamma_log_likelihood(params: np.ndarray, x: np.ndarray, m: np.ndarray) -> np.ndarray:
    p, q, v = params
    return (
        special.gammaln(p * x + q)
        - special.gammaln(p * x)
        - special.gammaln(q)
        + q * np.log(v)
        + (p * x - 1.0) * np.log(m)
        + (p * x) * np.log(x)
        - (p * x + q) * np.log(x * m + v)
    )


def fit_gamma_gamma(frequency: ArrayLike, monetary: ArrayLike) -> GammaGammaParams:
    """Fit on customers with at least one purchase and a positive mean order value.

    ``frequency`` here is the number of purchase occasions behind ``monetary`` (x + 1 in BG/NBD
    terms), because the mean value is taken over every order, the first one included.
    """
    x = np.asarray(frequency, dtype=float)
    m = np.asarray(monetary, dtype=float)
    keep = (x >= 1) & np.isfinite(m) & (m > 0)
    x, m = x[keep], m[keep]
    if x.size < 10:
        raise ValueError("Gamma-Gamma needs at least ten customers with positive spend.")

    def objective(log_params: np.ndarray) -> float:
        return -float(_gamma_gamma_log_likelihood(np.exp(log_params), x, m).mean())

    start = np.log([1.0, 2.0, float(np.median(m))])
    result = optimize.minimize(objective, start, method="Nelder-Mead", options={"maxiter": 4000})
    result = optimize.minimize(objective, result.x, method="L-BFGS-B")
    p, q, v = np.exp(result.x)
    return GammaGammaParams(p=float(p), q=float(q), v=float(v))


def expected_order_value(
    params: GammaGammaParams, frequency: ArrayLike, monetary: ArrayLike
) -> np.ndarray:
    """Posterior mean order value: a weighted blend of the customer's own mean and the prior.

    A customer with no usable spend history (zero orders, or a non-positive mean) gets the
    population mean, which is the honest answer when the data says nothing.
    """
    x = np.asarray(frequency, dtype=float)
    m = np.asarray(monetary, dtype=float)
    usable = (x >= 1) & np.isfinite(m) & (m > 0)
    x_safe = np.where(usable, x, 0.0)
    m_safe = np.where(usable, m, 0.0)
    p, q, v = params.p, params.q, params.v
    blended = (p * (v + x_safe * m_safe)) / (p * x_safe + q - 1.0)
    return np.where(usable, blended, params.population_mean_value)


# --------------------------------------------------------------------------------------
# Combined
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbabilisticCLV:
    """A fitted BG/NBD + Gamma-Gamma pair, scored on any snapshot frame."""

    bgnbd: BGNBDParams
    gamma_gamma: GammaGammaParams
    fitted_on: pd.Timestamp
    n_customers: int

    def score(self, snapshots: pd.DataFrame, *, horizon_days: int = HORIZON_DAYS) -> pd.DataFrame:
        inputs = rfm_inputs(snapshots)
        x, t_x, T = inputs["x"].to_numpy(), inputs["t_x"].to_numpy(), inputs["T"].to_numpy()
        purchases = expected_purchases(self.bgnbd, horizon_days, x, t_x, T)
        value = expected_order_value(
            self.gamma_gamma, snapshots["frequency"].to_numpy(dtype=float), inputs["m"]
        )
        return pd.DataFrame(
            {
                "p_alive": probability_alive(self.bgnbd, x, t_x, T),
                "p_churn_bgnbd": probability_no_purchase(self.bgnbd, horizon_days, x, t_x, T),
                "expected_purchases": purchases,
                "expected_order_value": value,
                "clv_bgnbd": purchases * value,
            },
            index=snapshots.index,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "bgnbd": self.bgnbd.as_dict(),
            "gamma_gamma": self.gamma_gamma.as_dict(),
            "fitted_on": str(self.fitted_on.date()),
            "n_customers": self.n_customers,
        }


def fit_probabilistic_clv(snapshot: pd.DataFrame) -> ProbabilisticCLV:
    """Fit both models on the customers in a single snapshot.

    One snapshot, not a stack of them: the same customer at twenty dates would be twenty
    correlated copies of one history, and the likelihood would treat them as independent.
    The snapshot passed in is the training boundary, so every input predates the test window.
    """
    dates = pd.to_datetime(snapshot["snapshot_date"]).unique()
    if len(dates) != 1:
        raise ValueError("fit_probabilistic_clv expects exactly one snapshot date.")
    buyers = snapshot.loc[snapshot["frequency"] > 0]
    inputs = rfm_inputs(buyers)
    bgnbd = fit_bgnbd(inputs["x"], inputs["t_x"], inputs["T"])
    gamma_gamma = fit_gamma_gamma(buyers["frequency"], inputs["m"])
    return ProbabilisticCLV(
        bgnbd=bgnbd,
        gamma_gamma=gamma_gamma,
        fitted_on=pd.Timestamp(dates[0]),
        n_customers=len(buyers),
    )


def calibration_by_frequency(
    actual_purchases: ArrayLike, predicted_purchases: ArrayLike, x: ArrayLike, *, max_x: int = 7
) -> pd.DataFrame:
    """Mean predicted against mean actual holdout purchases, grouped by repeat count.

    The standard BG/NBD validation chart. Repeat counts above ``max_x`` are pooled because the
    groups get too small to read, and the pooled bucket is labelled ``max_x+``.
    """
    frame = pd.DataFrame(
        {
            "x": np.minimum(np.asarray(x, dtype=float), max_x).astype(int),
            "actual": np.asarray(actual_purchases, dtype=float),
            "predicted": np.asarray(predicted_purchases, dtype=float),
        }
    )
    table = (
        frame.groupby("x")
        .agg(
            customers=("actual", "size"), actual=("actual", "mean"), predicted=("predicted", "mean")
        )
        .reset_index()
    )
    table["label"] = table["x"].astype(str)
    table.loc[table["x"] == max_x, "label"] = f"{max_x}+"
    return table
