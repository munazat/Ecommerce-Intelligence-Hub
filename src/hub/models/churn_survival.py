"""Time-to-lapse survival analysis: *when* customers go quiet, not just whether.

The classifier answers "will this customer order in the next 90 days?". Survival analysis
answers the question underneath it -- how long does a new customer typically stay active, and
what about their first order predicts that? -- and it does so without discarding the customers
who have not lapsed *yet*, which is what a naive "average lifetime" calculation silently does.

Definitions (the 90-day window matches the churn label, so the two analyses agree):

* **Start**: the customer's first purchase occasion.
* **Event (lapse)**: the first gap of more than 90 days after a purchase. The lapse is dated at
  the purchase that preceded the gap, so duration is "days the customer stayed active".
* **Censoring**: a customer whose last purchase is within 90 days of the end of the data has
  not had the chance to show a 90-day gap. They are censored at their last purchase -- the
  data says they lasted at least that long, and nothing more.

Covariates are taken from the *first order only*. Anything later would be measured during the
very lifetime it is supposed to predict, which is survival analysis's version of leakage
(immortal-time bias): a customer with ten orders "survived" partly by definition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test

LAPSE_DAYS = 90

COX_COVARIATES = (
    "log_first_order_value",
    "log_first_order_lines",
    "is_uk",
    "acquired_in_q4",
)


def purchase_occasions(orders: pd.DataFrame) -> pd.DataFrame:
    """Purchase invoices with a known customer; refunds and adjustments are not activity."""
    mask = orders["customer_id"].notna() & ~orders["is_cancellation"] & ~orders["is_adjustment"]
    return orders.loc[mask].sort_values(["customer_id", "invoice_date"])


def lifetimes(orders: pd.DataFrame, *, lapse_days: int = LAPSE_DAYS) -> pd.DataFrame:
    """One row per customer: duration, event flag and first-order covariates."""
    purchases = purchase_occasions(orders)
    if purchases.empty:
        raise ValueError("No purchase occasions to build lifetimes from.")
    data_end = orders["invoice_date"].max()
    threshold = pd.Timedelta(days=lapse_days)

    purchases = purchases.assign(
        next_purchase=purchases.groupby("customer_id")["invoice_date"].shift(-1)
    )
    gap = purchases["next_purchase"] - purchases["invoice_date"]
    # A purchase is a lapse point if the next purchase came too late, or never came and the
    # window to see one has fully elapsed.
    no_next = purchases["next_purchase"].isna() & (
        purchases["invoice_date"] + threshold <= data_end
    )
    purchases = purchases.assign(is_lapse_point=(gap > threshold) | no_next)

    first = purchases.groupby("customer_id").first()
    lapse = (
        purchases.loc[purchases["is_lapse_point"]].groupby("customer_id")["invoice_date"].first()
    )
    last = purchases.groupby("customer_id")["invoice_date"].max()

    frame = pd.DataFrame(index=first.index)
    frame["first_purchase"] = first["invoice_date"]
    frame["event"] = frame.index.isin(lapse.index)
    end = lapse.reindex(frame.index).fillna(last)
    frame["duration_days"] = (end - frame["first_purchase"]).dt.total_seconds() / 86400.0
    # A lapse on the day of the first order is a lifetime of zero days; lifelines needs
    # strictly positive durations, and half a day is below the resolution of the data.
    frame["duration_days"] = frame["duration_days"].clip(lower=0.5)

    frame["first_order_value"] = first["gross_revenue"]
    frame["first_order_lines"] = first["line_count"]
    frame["log_first_order_value"] = np.log1p(first["gross_revenue"].clip(lower=0))
    frame["log_first_order_lines"] = np.log1p(first["line_count"])
    frame["is_uk"] = (first["country"] == "United Kingdom").astype(float)
    frame["acquired_in_q4"] = (frame["first_purchase"].dt.quarter == 4).astype(float)
    return frame.reset_index()


@dataclass(frozen=True)
class SurvivalResult:
    km_table: pd.DataFrame
    median_survival_days: dict[str, float]
    logrank_p: float
    cox_summary: pd.DataFrame
    concordance: float
    ph_test: pd.DataFrame

    @property
    def ph_violations(self) -> list[str]:
        """Covariates whose Schoenfeld-residual test rejects proportional hazards at 5%."""
        return [str(name) for name in self.ph_test.index[self.ph_test["p"] < 0.05]]


def kaplan_meier_by_group(
    frame: pd.DataFrame, group: str, *, timeline: np.ndarray | None = None
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Survival curves per group on a shared timeline, plus each group's median lifetime."""
    timeline = timeline if timeline is not None else np.arange(0, 731, 15)
    curves, medians = [], {}
    for name, part in frame.groupby(group, observed=True):
        # Fitted twice: once on the raw event times for an exact median, once on the shared
        # grid so curves from different groups line up row for row.
        exact = KaplanMeierFitter().fit(part["duration_days"], part["event"])
        fitter = KaplanMeierFitter().fit(part["duration_days"], part["event"], timeline=timeline)
        survival = fitter.survival_function_.iloc[:, 0]
        ci = fitter.confidence_interval_survival_function_
        curves.append(
            pd.DataFrame(
                {
                    "group": str(name),
                    "day": timeline,
                    "survival": survival.to_numpy(),
                    "ci_low": ci.iloc[:, 0].to_numpy(),
                    "ci_high": ci.iloc[:, 1].to_numpy(),
                    "at_risk": [int((part["duration_days"] >= t).sum()) for t in timeline],
                }
            )
        )
        medians[str(name)] = float(exact.median_survival_time_)
    return pd.concat(curves, ignore_index=True), medians


def first_order_value_band(frame: pd.DataFrame) -> pd.Series:
    """Terciles of first-order value -- an acquisition-time segmentation, so it cannot leak."""
    return pd.qcut(
        frame["first_order_value"].rank(method="first"),
        3,
        labels=["low first order", "mid first order", "high first order"],
    )


def analyse(orders: pd.DataFrame) -> tuple[pd.DataFrame, SurvivalResult]:
    frame = lifetimes(orders)
    frame["first_order_band"] = first_order_value_band(frame)

    km, medians = kaplan_meier_by_group(frame, "first_order_band")
    logrank = multivariate_logrank_test(
        frame["duration_days"], frame["first_order_band"], frame["event"]
    )

    model_frame = frame.loc[:, [*COX_COVARIATES, "duration_days", "event"]]
    cox = CoxPHFitter(penalizer=0.01).fit(model_frame, "duration_days", "event")
    ph = proportional_hazard_test(cox, model_frame, time_transform="rank").summary

    summary = cox.summary.loc[
        :, ["coef", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]
    ].rename(
        columns={
            "exp(coef)": "hazard_ratio",
            "exp(coef) lower 95%": "hr_ci_low",
            "exp(coef) upper 95%": "hr_ci_high",
        }
    )
    return frame, SurvivalResult(
        km_table=km,
        median_survival_days=medians,
        logrank_p=float(logrank.p_value),
        cox_summary=summary,
        concordance=float(cox.concordance_index_),
        ph_test=ph.loc[:, ["test_statistic", "p"]],
    )
