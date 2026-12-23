"""Turn TreeSHAP contributions into sentences an account manager can act on.

The numbers come from the booster (``ChurnModel.contributions``); this module only orders
them and words them. Nothing here invents a driver: every sentence names a feature, states the
customer's actual value for it, and says which way it pushed the risk.

Contributions are in log-odds, the model's native scale. They add up exactly -- base value
plus contributions equals the raw log-odds -- which is why they are ranked here rather than
converted to probability points first: probability effects do not add, so a "this feature
moved risk by 12 points" sentence would depend on the order the features were applied in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hub.features.engineering import FEATURE_DESCRIPTIONS

_MONEY = {"monetary", "net_revenue", "gross_revenue", "revenue_per_month"}
_DAYS = {"recency_days", "tenure_days", "avg_days_between_orders"}
_PERCENT = {"return_rate"}
_RATIO = {"overdue_ratio"}
_MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


@dataclass(frozen=True)
class Driver:
    feature: str
    value: float
    contribution: float

    @property
    def direction(self) -> str:
        return "raises" if self.contribution > 0 else "lowers"

    def as_dict(self) -> dict[str, object]:
        return {
            "feature": self.feature,
            "value": None if not np.isfinite(self.value) else float(self.value),
            "contribution": float(self.contribution),
            "direction": self.direction,
            "sentence": self.text(),
        }

    def text(self) -> str:
        description = FEATURE_DESCRIPTIONS.get(self.feature, self.feature.replace("_", " "))
        value = format_value(self.feature, self.value)
        return f"{description[0].upper()}{description[1:]} ({value}) {self.direction} churn risk."


def format_value(feature: str, value: float) -> str:  # noqa: PLR0911 - one branch per unit
    if value is None or not np.isfinite(value):
        return "not yet observed"
    if feature in _MONEY:
        return f"£{value:,.0f}"
    if feature in _DAYS:
        return f"{value:,.0f} days"
    if feature in _PERCENT:
        return f"{value:.1%}"
    if feature in _RATIO:
        return f"{value:.1f}x the usual gap"
    if feature == "is_single_purchase":
        return "yes" if value >= 0.5 else "no"
    if feature == "snapshot_month":
        return _MONTHS[int(value) - 1]
    if float(value).is_integer():
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def top_drivers(contributions: pd.Series, features: pd.Series, *, n: int = 3) -> list[Driver]:
    """The ``n`` features with the largest absolute push on this customer's risk."""
    contribution = contributions.drop(labels=["base_value"], errors="ignore")
    order = contribution.abs().sort_values(ascending=False).index[:n]
    return [
        Driver(feature=name, value=float(features[name]), contribution=float(contribution[name]))
        for name in order
    ]


def explain_customer(
    contributions: pd.Series, features: pd.Series, *, n: int = 3
) -> dict[str, object]:
    """A short structured explanation: headline drivers on each side, plus their sentences."""
    contribution = contributions.drop(labels=["base_value"], errors="ignore")
    raising = contribution[contribution > 0].sort_values(ascending=False).index[:n]
    lowering = contribution[contribution < 0].sort_values().index[:n]

    def drivers(names: pd.Index) -> list[dict[str, object]]:
        return [
            Driver(name, float(features[name]), float(contribution[name])).as_dict()
            for name in names
        ]

    return {
        "base_log_odds": float(contributions.get("base_value", np.nan)),
        "raises_risk": drivers(raising),
        "lowers_risk": drivers(lowering),
        "summary": [driver.text() for driver in top_drivers(contributions, features, n=n)],
    }


def global_importance(contributions: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute contribution per feature: the SHAP summary bar chart, as a table."""
    values = contributions.drop(columns=["base_value"], errors="ignore").abs().mean()
    table = values.sort_values(ascending=False).rename("mean_abs_contribution").to_frame()
    table["share"] = table["mean_abs_contribution"] / table["mean_abs_contribution"].sum()
    table["description"] = [FEATURE_DESCRIPTIONS.get(name, name) for name in table.index]
    return table.reset_index(names="feature")
