"""Experiment design for the retention campaign, and why churn risk is not uplift.

Two tools, one argument.

**Power and sample size.** The targeting optimiser rests on an assumed save rate. The only
honest way to replace that assumption with a number is a randomised holdout: contact a random
part of the target list, hold the rest back, compare 90-day repurchase. ``sample_size`` says how
many customers each arm needs to detect a given uplift; ``minimum_detectable_uplift`` turns the
question around for a list of fixed size, which is the question a business with ~1,500 targetable
customers per quarter actually faces.

**Uplift versus risk -- a labelled simulation.** A churn model ranks customers by how likely
they are to leave. A campaign should rank them by how much contacting them *changes* that.
These are different lists: a customer who is certain to leave whatever happens has the highest
risk and zero uplift ("lost causes"), and a loyal customer who would buy anyway has the lowest
risk and zero uplift too ("sure things"). ``simulate_campaign`` builds a campaign on the *real*
scored customers with a *synthetic*, explicitly stated treatment effect, and ``t_learner_uplift``
shows a two-model uplift estimator recovering it where churn-risk ranking does not.

Nothing in the simulation is presented as an observed result. It exists to show the method and
the failure mode, and every artefact it produces is labelled SIMULATED.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

SIMULATION_LABEL = "SIMULATED -- synthetic treatment effect on real customer scores"


def sample_size(
    baseline_rate: float,
    uplift: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
) -> int:
    """Customers needed in the *control* arm to detect an absolute ``uplift`` in purchase rate.

    Two-sided two-proportion z-test via Cohen's h. ``ratio`` is treatment size over control size;
    a retention team usually wants most of the list treated, so ratios of 3-4 are common and
    cost statistical power that this function makes visible.
    """
    if not 0.0 < baseline_rate < 1.0:
        raise ValueError("baseline_rate must lie strictly between 0 and 1.")
    if not 0.0 < baseline_rate + uplift <= 1.0 or uplift == 0:
        raise ValueError("baseline_rate + uplift must be a valid, different probability.")
    effect = abs(proportion_effectsize(baseline_rate + uplift, baseline_rate))
    n = NormalIndPower().solve_power(effect_size=effect, alpha=alpha, power=power, ratio=ratio)
    return int(np.ceil(n))


def minimum_detectable_uplift(
    baseline_rate: float,
    n_control: int,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
) -> float:
    """Smallest absolute uplift a test of this size detects with the stated power."""
    effect = NormalIndPower().solve_power(nobs1=n_control, alpha=alpha, power=power, ratio=ratio)
    # Invert Cohen's h: h = 2 asin(sqrt(p1)) - 2 asin(sqrt(p0)).
    p1 = np.sin(np.arcsin(np.sqrt(baseline_rate)) + effect / 2.0) ** 2
    return float(min(p1, 1.0) - baseline_rate)


def power_table(
    baseline_rate: float,
    uplifts: tuple[float, ...] = (0.02, 0.03, 0.05, 0.08, 0.10),
    *,
    ratio: float = 1.0,
) -> pd.DataFrame:
    rows = []
    for uplift in uplifts:
        n_control = sample_size(baseline_rate, uplift, ratio=ratio)
        rows.append(
            {
                "uplift": uplift,
                "control": n_control,
                "treatment": int(np.ceil(n_control * ratio)),
                "total": n_control + int(np.ceil(n_control * ratio)),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Uplift simulation
# --------------------------------------------------------------------------------------


def true_uplift(p_churn: np.ndarray, recency_days: np.ndarray) -> np.ndarray:
    """The synthetic treatment effect: an assumption, stated in full.

    Contact helps most for customers on the fence -- churn probability near the middle -- and
    for those who bought recently enough to remember the brand. It does almost nothing for
    near-certain churners or near-certain buyers. Peak uplift is 12 percentage points.
    """
    fence = np.exp(-(((p_churn - 0.5) / 0.18) ** 2))
    memory = np.exp(-np.asarray(recency_days, dtype=float) / 120.0)
    return 0.12 * fence * (0.4 + 0.6 * memory)


@dataclass(frozen=True)
class SimulatedCampaign:
    frame: pd.DataFrame
    label: str = SIMULATION_LABEL


def simulate_campaign(scored: pd.DataFrame, *, seed: int = 7) -> SimulatedCampaign:
    """Randomise half the customers to contact and draw 90-day purchases under the true effect."""
    rng = np.random.default_rng(seed)
    p_churn = scored["p_churn"].to_numpy(dtype=float)
    uplift = true_uplift(p_churn, scored["recency_days"].to_numpy())
    treated = rng.random(len(scored)) < 0.5
    buy_probability = np.clip(1.0 - p_churn + treated * uplift, 0.0, 1.0)
    bought = rng.random(len(scored)) < buy_probability
    frame = scored.assign(treated=treated, bought=bought, true_uplift=uplift)
    return SimulatedCampaign(frame=frame.reset_index(drop=True))


UPLIFT_FEATURES = ("p_churn", "recency_days", "frequency", "monetary", "tenure_days")


def t_learner_uplift(
    train: pd.DataFrame, score: pd.DataFrame, *, features: tuple[str, ...] = UPLIFT_FEATURES
) -> np.ndarray:
    """Two-model (T-learner) uplift: P(buy | treated, x) - P(buy | control, x)."""
    estimates = []
    for arm in (True, False):
        part = train.loc[train["treated"] == arm]
        model = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, random_state=0
        )
        model.fit(part.loc[:, list(features)].fillna(0.0), part["bought"].astype(int))
        estimates.append(model.predict_proba(score.loc[:, list(features)].fillna(0.0))[:, 1])
    return estimates[0] - estimates[1]


def qini_curve(
    treated: np.ndarray, outcome: np.ndarray, score: np.ndarray, *, points: int = 20
) -> pd.DataFrame:
    """Incremental buyers gained by treating the top fraction of a ranking (Qini curve).

    At each cut, uplift is estimated from the randomised arms inside the cut: treated buy rate
    minus control buy rate, times the number of customers in the cut. A ranking that puts the
    persuadable customers first rises steeply; a random ranking rises in a straight line.
    """
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    t = np.asarray(treated, dtype=bool)[order]
    y = np.asarray(outcome, dtype=float)[order]
    rows = []
    for fraction in np.linspace(1.0 / points, 1.0, points):
        k = int(np.ceil(len(order) * fraction))
        tk, yk = t[:k], y[:k]
        has_both_arms = tk.any() and (~tk).any()
        gain = (yk[tk].mean() - yk[~tk].mean()) * k if has_both_arms else 0.0
        rows.append({"fraction": float(fraction), "incremental_buyers": float(gain)})
    return pd.DataFrame(rows)


def uplift_comparison(campaign: SimulatedCampaign, *, seed: int = 11) -> dict[str, object]:
    """Fit the T-learner on half the simulated campaign; compare rankings on the other half."""
    frame = campaign.frame
    rng = np.random.default_rng(seed)
    fit_mask = rng.random(len(frame)) < 0.5
    train, holdout = frame.loc[fit_mask], frame.loc[~fit_mask].reset_index(drop=True)
    estimated = t_learner_uplift(train, holdout)
    rankings = {
        "T-learner uplift": estimated,
        "Churn risk (highest first)": holdout["p_churn"].to_numpy(),
        "True uplift (oracle)": holdout["true_uplift"].to_numpy(),
        "Random": rng.random(len(holdout)),
    }
    curves = {
        name: qini_curve(holdout["treated"], holdout["bought"], score)
        for name, score in rankings.items()
    }
    top = int(np.ceil(len(holdout) * 0.3))
    captured = {
        name: float(
            holdout["true_uplift"].to_numpy()[np.argsort(-score, kind="stable")[:top]].sum()
        )
        for name, score in rankings.items()
    }
    return {
        "label": campaign.label,
        "customers": len(frame),
        "holdout_customers": len(holdout),
        "true_mean_uplift": float(frame["true_uplift"].mean()),
        "observed_ate": float(
            frame.loc[frame["treated"], "bought"].mean()
            - frame.loc[~frame["treated"], "bought"].mean()
        ),
        "estimate_true_correlation": float(np.corrcoef(estimated, holdout["true_uplift"])[0, 1]),
        "true_uplift_in_top_30pct": captured,
        "curves": curves,
    }
