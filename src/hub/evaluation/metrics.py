"""Scoring for churn and CLV models: the metrics that survive an interview question.

Accuracy is deliberately absent. Pooled 90-day churn runs at 42.9% and moves from 31.3% to
57.9% across snapshots, so a model that predicts "nobody churns" scores respectably on
accuracy and is worth nothing. Everything here answers a question the stakeholder actually
has:

* can I rank customers?            -> PR-AUC, lift, cumulative gains
* can I multiply the output by money? -> calibration table, Brier score
* does the revenue model land close and in the right order? -> MAE, RMSE, bias, Spearman
* how much of the money does the top of the list hold? -> captured revenue share
* is one model genuinely better, or is that noise?     -> paired bootstrap CI

The paired bootstrap is the load-bearing one. Resampling each model independently gives two
intervals that can overlap while the models really differ, and vice versa. Drawing the *same*
resampled rows for both models puts the interval on the difference, which is the quantity a
model comparison table actually claims.

Rank metrics are undefined when a sample contains only one class, so they return ``nan``
rather than raising. That is not softness: it lets the bootstrap drop degenerate resamples
instead of aborting a thousand-draw comparison, and ``nan`` propagates visibly into any table
built from it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

DEFAULT_SEED = 42
DEFAULT_FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.50)

Statistic = Callable[[np.ndarray, np.ndarray], float]


def pr_auc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Area under the precision-recall curve. ``nan`` if only one class is present."""
    y = _as_binary(y_true)
    positives = float(y.sum())
    if positives in (0.0, float(y.size)):
        return float("nan")
    return float(average_precision_score(y, np.asarray(y_score, dtype=float)))


def roc_auc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Area under the ROC curve. ``nan`` if only one class is present."""
    y = _as_binary(y_true)
    positives = float(y.sum())
    if positives in (0.0, float(y.size)):
        return float("nan")
    return float(roc_auc_score(y, np.asarray(y_score, dtype=float)))


def brier(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Mean squared error of the probability forecast.

    This is the metric that decides whether a score can be multiplied by pounds. A model with
    a better PR-AUC but a worse Brier score ranks well while misstating how much money is at
    stake, which is the wrong trade for a budget-allocation decision.
    """
    return float(brier_score_loss(_as_binary(y_true), np.asarray(y_prob, dtype=float)))


def calibration_table(y_true: ArrayLike, y_prob: ArrayLike, *, n_bins: int = 10) -> pd.DataFrame:
    """Predicted probability against realised rate, per score bin.

    Bins are cut on quantiles of the score, not on equal width. With a 43% positive class the
    scores pile up in the middle, so equal-width bins leave the extremes nearly empty and the
    "curve" becomes three populated points pretending to be ten.

    ``gap`` is realised minus predicted: positive means the model understates risk in that
    bin. Read down the column and the sign pattern is what tells you whether isotonic
    recalibration will help or whether the model is simply miscalibrated in one tail.
    """
    y = _as_binary(y_true)
    prob = np.asarray(y_prob, dtype=float)
    if y.size != prob.size:
        raise ValueError("y_true and y_prob must have the same length.")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    edges = np.unique(np.quantile(prob, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 3:
        raise ValueError("Scores are too concentrated to bin into a calibration curve.")

    index = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, edges.size - 2)
    rows = []
    for bin_number in range(edges.size - 1):
        mask = index == bin_number
        if not mask.any():
            continue
        predicted = float(prob[mask].mean())
        realised = float(y[mask].mean())
        rows.append(
            {
                "bin": bin_number + 1,
                "customers": int(mask.sum()),
                "mean_predicted": predicted,
                "realised_rate": realised,
                "gap": realised - predicted,
                "score_low": float(edges[bin_number]),
                "score_high": float(edges[bin_number + 1]),
            }
        )
    return pd.DataFrame(rows)


def lift_at_fraction(y_true: ArrayLike, y_score: ArrayLike, *, fraction: float = 0.10) -> float:
    """Positive rate in the top ``fraction`` of the ranked list, over the base rate.

    Defaults to the top decile. A lift of 1.0 means the model ranks no better than drawing
    names at random, which is the honest baseline every model in this project is compared to.
    """
    y = _as_binary(y_true)
    base = float(y.mean())
    if base in (0.0, 1.0):
        return float("nan")
    top = _top_mask(np.asarray(y_score, dtype=float), fraction)
    return float(y[top].mean() / base)


def cumulative_gains(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
) -> pd.DataFrame:
    """How much of the positive class each slice of the ranked list captures.

    This is the table behind the "captured churners in the top 20%" chart, and it is what
    turns a model into a staffing decision: the fraction of the list a team can actually
    contact, against the share of at-risk revenue that reaches them.
    """
    y = _as_binary(y_true)
    score = np.asarray(y_score, dtype=float)
    total_positives = float(y.sum())
    base = float(y.mean())
    if y.size != score.size:
        raise ValueError("y_true and y_score must have the same length.")

    rows = []
    for fraction in fractions:
        top = _top_mask(score, fraction)
        captured = float(y[top].sum())
        customers = int(top.sum())
        rows.append(
            {
                "fraction": float(fraction),
                "customers": customers,
                "positives_captured": int(captured),
                "capture_rate": captured / total_positives if total_positives else float("nan"),
                "lift": (captured / customers) / base if customers and base else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def captured_revenue_share(
    revenue: ArrayLike, y_score: ArrayLike, *, fraction: float = 0.20
) -> float:
    """Share of realised next-90-day revenue held by the top ``fraction`` of the ranking.

    The CLV analogue of lift, and the number the retention budget is actually sized against.
    Ranking customers well is only useful if the money sits where the ranking says it does.
    """
    money = np.asarray(revenue, dtype=float)
    score = np.asarray(y_score, dtype=float)
    if money.size != score.size:
        raise ValueError("revenue and y_score must have the same length.")
    total = float(money.sum())
    if total == 0.0:
        return float("nan")
    top = _top_mask(score, fraction)
    return float(money[top].sum() / total)


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Error and ordering for a money-valued target.

    ``bias`` is included because MAE and RMSE are both blind to direction, and a CLV model
    that systematically understates value will underfund every campaign built on it. Spearman
    is included because the decision layer ranks customers rather than quoting their CLV to
    the penny: a model can be badly wrong in absolute terms and still order the list correctly.
    """
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.size != predicted.size:
        raise ValueError("y_true and y_pred must have the same length.")
    if actual.size == 0:
        raise ValueError("regression_metrics needs at least one row.")

    error = predicted - actual
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "spearman": _spearman(actual, predicted),
        "mean_actual": float(actual.mean()),
        "mean_predicted": float(predicted.mean()),
    }


@dataclass(frozen=True)
class BootstrapComparison:
    """A paired bootstrap on the difference between two models' scores."""

    metric: str
    model_a: str
    model_b: str
    score_a: float
    score_b: float
    difference: float
    ci_low: float
    ci_high: float
    confidence: float
    n_bootstrap: int
    n_resampled: int
    share_a_better: float

    @property
    def excludes_zero(self) -> bool:
        """True when the interval on the difference does not contain zero."""
        return self.ci_low > 0.0 or self.ci_high < 0.0


def paired_bootstrap_ci(
    y_true: ArrayLike,
    score_a: ArrayLike,
    score_b: ArrayLike,
    *,
    statistic: Statistic,
    metric: str,
    model_a: str = "a",
    model_b: str = "b",
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> BootstrapComparison:
    """Resample rows once per draw and score both models on the same resample.

    Draws where the statistic is undefined -- a resample that happened to contain no positive
    class, which rank metrics cannot score -- are dropped rather than treated as a difference
    of zero. Counting them as zero would pull the interval toward "no difference between the
    models", which is precisely the conclusion the test exists to challenge.
    """
    y = np.asarray(y_true, dtype=float)
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    if not (y.size == a.size == b.size):
        raise ValueError("y_true, score_a and score_b must all have the same length.")
    if y.size < 2:
        raise ValueError("Need at least two rows to bootstrap.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1.")

    point_a = float(statistic(y, a))
    point_b = float(statistic(y, b))

    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_bootstrap):
        # Drawn one resample at a time: a (n_bootstrap x n_rows) index matrix would need
        # hundreds of megabytes on the full snapshot table.
        index = rng.integers(0, y.size, size=y.size)
        draw = statistic(y[index], a[index]) - statistic(y[index], b[index])
        if np.isfinite(draw):
            differences.append(draw)

    if not differences:
        raise ValueError(
            f"Every one of {n_bootstrap} bootstrap resamples produced an undefined "
            f"{metric}; the sample is too small or too one-sided to compare models on it."
        )

    array = np.asarray(differences)
    tail = (1.0 - confidence) / 2.0
    low, high = np.percentile(array, [tail * 100.0, (1.0 - tail) * 100.0])

    return BootstrapComparison(
        metric=metric,
        model_a=model_a,
        model_b=model_b,
        score_a=point_a,
        score_b=point_b,
        difference=point_a - point_b,
        ci_low=float(low),
        ci_high=float(high),
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        n_resampled=int(array.size),
        share_a_better=float((array > 0.0).mean()),
    )


def _as_binary(y_true: ArrayLike) -> np.ndarray:
    values = np.asarray(y_true)
    if values.dtype == bool:
        return values.astype(float)
    values = values.astype(float)
    if values.size and not np.isin(values, (0.0, 1.0)).all():
        raise ValueError("y_true must be binary (0/1 or boolean).")
    return values


def _spearman(actual: np.ndarray, predicted: np.ndarray) -> float:
    # Guarded explicitly because spearmanr on a constant array returns nan and emits a
    # warning that reads like a bug in the calling code rather than a property of the data.
    if np.unique(actual).size < 2 or np.unique(predicted).size < 2:
        return float("nan")
    return float(spearmanr(actual, predicted).statistic)


def _top_mask(score: np.ndarray, fraction: float) -> np.ndarray:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must lie in (0, 1].")
    if score.size == 0:
        raise ValueError("Cannot rank an empty score array.")
    size = max(1, int(np.ceil(score.size * fraction)))
    order = np.argsort(-score, kind="stable")
    mask = np.zeros(score.size, dtype=bool)
    mask[order[:size]] = True
    return mask
