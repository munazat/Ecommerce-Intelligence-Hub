"""Plain-English insight bullets, computed from the evidence files and never typed by hand.

Every sentence here is a template filled from a number the pipeline already produced
(``reports/*.json`` and the forecast artefacts). If a number changes, the sentence changes;
if a source file is missing, the bullet is skipped rather than guessed. That is the guardrail
that matters for client reporting: the prose can be wrong only if the computation is.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hub.analytics.data import PROJECT_ROOT

REPORTS_DIR = PROJECT_ROOT / "reports"
FORECAST_DIR = PROJECT_ROOT / "artifacts" / "forecast"


@dataclass(frozen=True)
class Insight:
    text: str
    source: str


def _load(name: str, reports_dir: Path) -> dict[str, Any] | None:
    path = reports_dir / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# Prefixes the brief can render with the PDF's built-in fonts; the rupee sign is not among
# them, so rupees are written "Rs".
CURRENCY_PREFIX = {"GBP": "£", "USD": "$", "EUR": "€", "PKR": "Rs ", "INR": "Rs ", "AUD": "A$",
                   "CAD": "C$", "NZD": "NZ$"}  # fmt: skip


def currency_prefix(currency: str | None) -> str:
    code = (currency or "GBP").upper()
    return CURRENCY_PREFIX.get(code, f"{code} ")


def money(value: float, currency: str | None = "GBP", *, short: bool = True) -> str:
    """A money amount in the store's currency, sign first: -£1,302, Rs 2.5m, $14k."""
    prefix = currency_prefix(currency)
    sign = "-" if value < 0 else ""
    value = abs(value)
    if short and value >= 1e6:
        return f"{sign}{prefix}{value / 1e6:,.2f}m"
    if short and value >= 1e4:
        return f"{sign}{prefix}{value / 1e3:,.0f}k"
    return f"{sign}{prefix}{value:,.0f}"


def gbp(value: float, *, short: bool = True) -> str:
    return money(value, "GBP", short=short)


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def trend_insights(weekly: pd.Series) -> list[Insight]:
    """Recent trading against the same weeks a year earlier."""
    if len(weekly) < 52 + 13:
        return []
    last13 = weekly.iloc[-13:].sum()
    prior13 = weekly.iloc[-13 - 52 : -52].sum()
    last4 = weekly.iloc[-4:].sum()
    prior4 = weekly.iloc[-4 - 52 : -52].sum()
    change13, change4 = last13 / prior13 - 1, last4 / prior4 - 1
    direction = "up" if change13 >= 0 else "down"
    return [
        Insight(
            f"Revenue over the last 13 weeks was {gbp(last13)}, {direction} "
            f"{pct(abs(change13))} on the same weeks last year; the last four weeks ran at "
            f"{'+' if change4 >= 0 else '-'}{pct(abs(change4))} year on year.",
            "artifacts/forecast/weekly_revenue.parquet",
        )
    ]


def reference_insights(reports_dir: Path = REPORTS_DIR) -> list[Insight]:  # noqa: PLR0912
    """The headline findings for the reference retailer, in decision order."""
    insights: list[Insight] = []
    weekly_path = FORECAST_DIR / "weekly_revenue.parquet"
    if weekly_path.exists():
        weekly = pd.read_parquet(weekly_path).set_index("week")["revenue"]
        insights += trend_insights(weekly)

    analysis = _load("analysis.json", reports_dir)
    if analysis:
        concentration = analysis["customer_concentration"]
        insights.append(
            Insight(
                f"{pct(concentration['share_of_customers_for_80pct'])} of customers generate "
                f"80% of revenue (Gini {concentration['gini']:.2f}): retention effort should be "
                "tiered by value, not spread evenly.",
                "reports/analysis.json",
            )
        )
        repeat = analysis["repeat_purchase"]
        insights.append(
            Insight(
                f"{pct(repeat['single_purchase_share'])} of buyers never place a second order; "
                "the second purchase is the highest-leverage retention moment.",
                "reports/analysis.json",
            )
        )

    forecast = _load("forecast.json", reports_dir)
    if forecast:
        quarter = forecast["next_quarter"]
        insights.append(
            Insight(
                f"Next 13 weeks are forecast at {gbp(quarter['total_median'])} "
                f"(80% range {gbp(quarter['total_lo80'])}-{gbp(quarter['total_hi80'])}), "
                f"{'+' if quarter['change_vs_last_year'] >= 0 else '-'}"
                f"{pct(abs(quarter['change_vs_last_year']))} on the same weeks last year.",
                "reports/forecast.json",
            )
        )

    models = _load("models.json", reports_dir)
    if models:
        production = models["production"]
        bands = production["risk_bands"]
        insights.append(
            Insight(
                f"{bands.get('high', 0):,} of {production['scored_customers']:,} customers are "
                f"high churn risk; {gbp(production['revenue_at_risk_90d'])} of 90-day revenue "
                "is at stake if they lapse.",
                "reports/models.json",
            )
        )

    decision = _load("decision.json", reports_dir)
    if decision:
        plan = decision["budget_plan"]
        policies = {row["policy"]: row for row in decision["policies"]}
        optimal = policies["Expected profit > 0 (optimal)"]
        threshold = policies["Churn probability > 0.5"]
        by_state = {row["customers"]: row["contacted"] for row in plan.get("by_state", [])}
        scenarios = {row["customers"]: row for row in decision.get("save_rate_scenarios", [])}
        split = (
            f" ({by_state.get('active', 0):,} active, {by_state.get('lapsed', 0):,} lapsed)"
            if by_state
            else ""
        )
        insights.append(
            Insight(
                f"A {gbp(plan['budget'])} retention budget is best spent on {plan['contacted']:,} "
                f"customers{split} for an expected {gbp(plan['expected_profit'])} profit, "
                "if the planning save rates hold (15% active, 5% lapsed).",
                "reports/decision.json",
            )
        )
        if "active" in scenarios and "lapsed" in scenarios:
            active, lapsed = scenarios["active"], scenarios["lapsed"]
            insights.append(
                Insight(
                    "Those rates are assumptions until a test measures them. The full planned "
                    f"list breaks even if {pct(active['break_even_save_rate'])} of at-risk "
                    f"active customers and {pct(lapsed['break_even_save_rate'])} of lapsed ones "
                    "come back; below that it loses money.",
                    "reports/decision.json",
                )
            )
        insights.append(
            Insight(
                f"Uncapped, the expected-profit rule contacts {optimal['contacted']:,} customers "
                f"for {gbp(optimal['expected_profit'])}; the usual 'above 50% risk' rule "
                f"contacts {threshold['contacted'] - optimal['contacted']:,} more for "
                f"{gbp(optimal['expected_profit'] - threshold['expected_profit'])} less, and "
                "contacting everyone loses "
                f"{gbp(-policies['Contact everyone']['expected_profit'])}.",
                "reports/decision.json",
            )
        )
    return insights


def reference_actions(reports_dir: Path = REPORTS_DIR) -> list[str]:
    actions: list[str] = []
    decision = _load("decision.json", reports_dir)
    if decision:
        plan = decision["budget_plan"]
        top = plan["segment_mix"][0] if plan["segment_mix"] else None
        actions.append(
            f"Run the retention campaign on the {plan['contacted']:,}-customer expected-profit "
            "list in reports/target_list.csv"
            + (f", led by {top['segment']} ({top['customers']} customers)." if top else ".")
        )
        actions.append(decision["experiment"]["verdict"])
    segments = _load("segments.json", reports_dir)
    if segments:
        for row in segments["strategy"][:3]:
            actions.append(f"{row['segment']}: {row['action']}")
    forecast = _load("forecast.json", reports_dir)
    if forecast:
        actions.append(
            "Plan stock and staffing to the forecast's 80% range, not its midpoint: the "
            "Christmas closure takes weekly revenue to about "
            f"{pct(forecast['series']['christmas_closure_factor'], 0)} of a normal week."
        )
    return actions
