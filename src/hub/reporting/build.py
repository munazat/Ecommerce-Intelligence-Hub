"""Build executive briefs as PDF.

    uv run python -m hub.reporting.build reference
    uv run python -m hub.reporting.build client --orders data/sample/shopify_orders_sample.csv \\
        --name "Sample Shopify store"

The reference brief summarises the full pipeline's evidence for the UK retailer. The client
brief is the product's lead magnet: one uploaded export in, a two-page brief out, with the
same models, the same guardrails and the client's own numbers.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hub import __version__  # noqa: E402
from hub.analytics.data import PROJECT_ROOT  # noqa: E402
from hub.decision import discounts, targeting  # noqa: E402
from hub.models.scoring import ScoringBundle  # noqa: E402
from hub.onboarding import (  # noqa: E402
    ClientAnalysis,
    DataCheck,
    analyse,
    load_orders,
    standardise,
)
from hub.reporting.insights import (  # noqa: E402
    currency_prefix,
    gbp,
    money,
    pct,
    reference_actions,
    reference_insights,
)
from hub.reporting.pdf import Kpi, ReportContext, build_pdf  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

METHODOLOGY = (
    "Churn risk is a LightGBM classifier evaluated on four held-out months it never saw "
    "(training snapshots purged so no label overlaps the test window), benchmarked against "
    "BG/NBD, logistic regression and a recency rule with paired bootstrap intervals; customers "
    "silent more than 90 days, whom it never learned from, are scored by BG/NBD, which matched "
    "their observed churn on held-out months. 90-day value is a hurdle model, P(buys) x "
    "expected spend if they buy, scaled by the share of past orders each customer kept, so "
    "cancelled orders never count as spend. Revenue forecasts are "
    "chosen by rolling-origin backtest against a seasonal-naive baseline, with interval "
    "coverage checked. Campaign economics are expected values under the stated assumptions; "
    "the save rate is an assumption until measured by the randomised holdout described above."
)

CLIENT_METHODOLOGY = (
    "The transferred churn model was validated on four held-out months of the reference "
    "retailer and, on a second real retailer it never saw (CDNOW), ranked active customers "
    "better than a recency rule at every date tested (ROC-AUC 0.69-0.72 against 0.58-0.61). "
    "90-day values come from this store's own BG/NBD and Gamma-Gamma models; on CDNOW the same "
    "method landed within 0.77-1.11x of the revenue that followed. Campaign economics are "
    "expected values under the stated assumptions; the save rate is an assumption until "
    "measured by a randomised holdout, which is why the brief gives scenarios and break-evens "
    "instead of one profit figure."
)

SEGMENT_ACTIONS_PATH = REPORTS_DIR / "segments.json"


def _segment_actions() -> dict[str, str]:
    if not SEGMENT_ACTIONS_PATH.exists():
        return {}
    payload = json.loads(SEGMENT_ACTIONS_PATH.read_text(encoding="utf-8"))
    return {row["segment"]: row["action"] for row in payload["strategy"]}


def reference_context(reports_dir: Path = REPORTS_DIR) -> ReportContext:
    models = json.loads((reports_dir / "models.json").read_text(encoding="utf-8"))
    forecast = json.loads((reports_dir / "forecast.json").read_text(encoding="utf-8"))
    decision = json.loads((reports_dir / "decision.json").read_text(encoding="utf-8"))
    segments = json.loads((reports_dir / "segments.json").read_text(encoding="utf-8"))
    weekly = pd.read_parquet(PROJECT_ROOT / "artifacts" / "forecast" / "weekly_revenue.parquet")
    production = models["production"]
    quarter = forecast["next_quarter"]

    strategy = {row["segment"]: row for row in segments["strategy"]}
    table = pd.DataFrame(
        [
            {
                "Segment": row["segment"],
                "Customers": f"{row['customers']:,}",
                "Revenue share": pct(row["gross_revenue_share"], 0),
                "Churn (active)": pct(row["churn_rate_among_active"], 0),
                "Action": strategy.get(row["segment"], {}).get("action", ""),
            }
            for row in segments["segments"]
        ]
    )
    assumptions = decision["assumptions"]
    return ReportContext(
        title="Customer Intelligence Brief",
        subtitle=(
            "UK online gift and homeware retailer · Online Retail II, Dec 2009 - Dec 2011 · "
            f"Scored {production['scoring_date']}"
        ),
        data_as_of=production["data_through"],
        version=f"{__version__}+{production['scoring_date']}",
        kpis=[
            Kpi("Net revenue, last 52 weeks", gbp(float(weekly["revenue"].iloc[-52:].sum()))),
            Kpi(
                "Forecast, next 13 weeks",
                gbp(quarter["total_median"]),
                f"80%: {gbp(quarter['total_lo80'])}-{gbp(quarter['total_hi80'])}",
            ),
            Kpi(
                "Customers scored",
                f"{production['scored_customers']:,}",
                f"{production['risk_bands'].get('high', 0):,} high risk",
            ),
            Kpi(
                "90-day revenue at risk",
                gbp(production["revenue_at_risk_90d"]),
                "P(churn) x spend if retained",
            ),
        ],  # fmt: skip
        insights=[insight.text for insight in reference_insights(reports_dir)],
        actions=reference_actions(reports_dir),
        table=table,
        table_title=(
            f"Segments at the {pd.Timestamp(segments['snapshot']['date']):%B %Y} snapshot, "
            "with the observed 90-day churn that followed"
        ),
        images=[
            (
                FIGURES_DIR / "forecast_next_quarter.png",
                "Weekly revenue forecast with 80% and 95% intervals.",
            ),
            (
                FIGURES_DIR / "decision_profit_curve.png",
                "Cumulative expected campaign profit by number of customers contacted.",
            ),
        ],  # fmt: skip
        methodology=METHODOLOGY,
        assumptions={
            "margin": pct(assumptions["margin"], 0),
            "voucher": pct(assumptions["discount"], 0),
            "contact cost": f"£{assumptions['contact_cost']:.2f}",
            "save rate": f"{pct(assumptions['save_rate'], 0)} active, "
            f"{pct(assumptions.get('lapsed_save_rate', assumptions['save_rate']), 0)} lapsed",
            "voucher redemption by non-churners": pct(assumptions["redemption_rate"], 0),
        },
    )


def _client_charts(analysis: ClientAnalysis, directory: Path) -> list[tuple[Path, str]]:
    customers = analysis.customers
    currency = analysis.kpis.get("currency", "GBP")
    prefix = currency_prefix(currency).strip()
    by_segment = (
        customers.groupby("segment")
        .agg(customers=("customer_id", "size"), at_risk=("p_churn", "mean"),
             value=("expected_revenue_90d", "sum"))
        .sort_values("value")
    )  # fmt: skip
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.barh(by_segment.index, by_segment["value"] / 1e3, color="#2a9d8f")
    for y, (value, risk) in enumerate(zip(by_segment["value"], by_segment["at_risk"], strict=True)):
        ax.text(
            value / 1e3, y, f"  {money(value, currency)} · {risk:.0%} risk", va="center", fontsize=8
        )
    ax.set(
        xlabel=f"Expected revenue, next 90 days ({prefix} thousands)",
        title="Where next quarter's revenue sits",
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    first = directory / "client_segments.png"
    fig.savefig(first, dpi=170)
    plt.close(fig)

    profit = customers["expected_profit"].to_numpy()
    curve = np.cumsum(np.sort(profit)[::-1])
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.plot(np.arange(1, curve.size + 1), curve, color="#14213d")
    best = int(np.argmax(curve))
    ax.axvline(best + 1, color="#999999", linestyle="--", linewidth=1)
    ax.axhline(0, color="#333333", linewidth=0.8)
    title = f"Contact the first {best + 1:,} customers; beyond that each contact loses money"
    ax.set(
        xlabel="Customers contacted (best first)",
        ylabel=f"Expected profit ({prefix})",
        title=title,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    second = directory / "client_profit_curve.png"
    fig.savefig(second, dpi=170)
    plt.close(fig)
    return [
        (first, "Expected 90-day revenue by segment, with mean churn risk."),
        (
            second,
            "Cumulative expected campaign profit under the planning assumptions. It depends on "
            "the save rate; see the scenarios.",
        ),
    ]


def _rate(value: float) -> str:
    return pct(value) if np.isfinite(value) else "never"


def _data_read(check: DataCheck | None) -> str:
    if check is None:
        return ""
    skipped = (
        "; ".join(f"{reason} ({count:,})" for reason, count in check.skipped.items())
        if check.skipped
        else "none"
    )
    return (
        f"Data read: {check.rows_read:,} rows, {check.rows_skipped:,} not usable ({skipped}). "
        f"Line revenue from {check.revenue_basis}; dates read {check.date_order}. "
    )


def client_context(
    analysis: ClientAnalysis,
    name: str,
    chart_dir: Path,
    leak: discounts.DiscountLeak | None = None,
) -> ReportContext:
    customers = analysis.customers
    kpis = analysis.kpis
    currency = kpis.get("currency", "GBP")
    assumptions = analysis.assumptions
    scenarios = analysis.scenarios.set_index("customers")

    def cash(value: float) -> str:
        return money(value, currency)

    high = customers.loc[customers["risk_band"] == "high"]
    at_stake = float((customers["p_churn"] * customers["expected_spend_if_active"]).sum())
    value_by_segment = customers.groupby("segment")["expected_revenue_90d"].sum()
    top_segment = str(value_by_segment.idxmax())
    top_share = float(value_by_segment.max() / max(value_by_segment.sum(), 1e-9))
    active, lapsed = scenarios.loc["active"], scenarios.loc["lapsed"]
    every = scenarios.loc["all"]
    insights = [
        f"{len(high):,} of {len(customers):,} customers are high churn risk; "
        f"{cash(at_stake)} of next-quarter revenue depends on keeping them.",
        f"{kpis['active_customers']:,} customers bought in the last 90 days and "
        f"{kpis['lapsed_customers']:,} have been silent longer. They need different campaigns "
        "and are planned separately.",
        f"{pct(1 - kpis['repeat_purchase_rate'])} of customers have ordered once; converting "
        "them to a second order is the cheapest growth available.",
        f"The {top_segment} segment holds the largest share of expected 90-day revenue "
        f"({pct(top_share, 0)}).",
        f"The planned list has {int(every['planned_contacts']):,} customers "
        f"({int(active['planned_contacts']):,} active, {int(lapsed['planned_contacts']):,} "
        f"lapsed). It breaks even if {_rate(active['break_even_save_rate'])} of at-risk active "
        f"customers and {_rate(lapsed['break_even_save_rate'])} of lapsed ones come back. "
        f"If 5% come back it makes {cash(every['planned_list_profit_at_5%'])}; at 10%, "
        f"{cash(every['planned_list_profit_at_10%'])}; at 15%, "
        f"{cash(every['planned_list_profit_at_15%'])}.",
        *(discounts.summary(leak, cash)[:-1] if leak is not None else []),
        *analysis.warnings,
    ]
    actions_by_segment = _segment_actions()
    actions = [
        f"Test before you scale: send the offer to {int(every['planned_contacts']):,} customers "
        "on the planned list except those the downloaded list marks 'hold out' (a random "
        "fifth). A month later, upload the list with a fresh export on Read my result: only the "
        "difference between the two groups measures what the campaign earned.",
        "Plan the win-back offer to lapsed customers separately from the retention nudge to "
        "active ones; the lapsed list needs a far smaller response to pay back.",
        *[
            f"{segment}: {actions_by_segment[segment]}"
            for segment in customers.groupby("segment")["expected_revenue_90d"].sum()
            .sort_values(ascending=False).index[:2]
            if segment in actions_by_segment
        ],
        *(
            [
                "Discount codes: send the next one to a random half of the customers who would "
                "get it and compare the halves before giving it to everyone; "
                f"{pct(leak.leak_share, 0)} of past discounts went to customers already buying."
            ]
            if leak is not None
            else []
        ),
        "Re-run this brief monthly from a fresh export; retrain the churn model on this store's "
        "own history once it covers fifteen months.",
    ]  # fmt: skip
    table = (
        customers.groupby("segment")
        .agg(Customers=("customer_id", "size"), risk=("p_churn", "mean"),
             value=("expected_revenue_90d", "sum"), contacts=("contact", "sum"))
        .sort_values("value", ascending=False)
        .reset_index()
    )  # fmt: skip
    table = pd.DataFrame(
        {
            "Segment": table["segment"],
            "Customers": table["Customers"].map("{:,}".format),
            "Mean churn risk": table["risk"].map(lambda v: pct(v, 0)),
            "Expected 90-day revenue": table["value"].map(cash),
            "Planned contacts": table["contacts"].astype(int).map("{:,}".format),
        }
    )
    return ReportContext(
        title=f"Customer Intelligence Brief: {name}",
        subtitle=(
            f"{kpis['orders']:,} orders from {kpis['customers']:,} customers, "
            f"{kpis['first_order']:%d %b %Y} - {kpis['last_order']:%d %b %Y}"
        ),
        data_as_of=f"{kpis['last_order']:%Y-%m-%d}",
        version=__version__,
        kpis=[
            Kpi(
                "Net revenue in export",
                cash(kpis["net_revenue"]),
                f"after {cash(kpis['refunds'])} refunds",
            ),
            Kpi("Repeat purchase rate", pct(kpis["repeat_purchase_rate"])),
            Kpi(
                "Expected revenue, 90 days",
                cash(kpis["expected_revenue_90d"]),
                "existing customers only",
            ),
            Kpi(
                "Planned list breaks even at",
                _rate(every["break_even_save_rate"]),
                "share of at-risk customers saved",
            ),
        ],  # fmt: skip
        insights=insights,
        actions=actions,
        table=table,
        table_title="Segments",
        images=_client_charts(analysis, chart_dir),
        methodology=" ".join([_data_read(analysis.check), *analysis.notes, CLIENT_METHODOLOGY]),
        assumptions={
            "currency": currency,
            "margin": pct(assumptions.margin, 0),
            "voucher": pct(assumptions.discount, 0),
            "contact cost": money(assumptions.contact_cost, currency, short=False),
            "planning save rate": f"{pct(assumptions.save_rate, 0)} active, "
            f"{pct(assumptions.lapsed_save_rate, 0)} lapsed",
            "voucher use by customers who would have bought anyway": pct(
                assumptions.redemption_rate, 0
            ),
        },
    )


def build_client_report(  # noqa: PLR0913 - every argument is a choice the upload page offers
    orders: Path | bytes,
    name: str,
    output: Path,
    mapping: dict[str, str] | None = None,
    *,
    dayfirst: bool | None = None,
    currency: str | None = None,
    assumptions: targeting.CampaignAssumptions | None = None,
) -> tuple[Path, ClientAnalysis]:
    standardised = standardise(load_orders(orders), mapping, dayfirst=dayfirst, currency=currency)
    analysis = analyse(
        standardised.lines,
        ScoringBundle.load(),
        customer_keys=standardised.customer_keys,
        assumptions=assumptions,
        currency=standardised.currency,
    )
    analysis.check = standardised.check
    leak = discounts.leak_check(standardised.orders) if standardised.has_discounts else None
    with tempfile.TemporaryDirectory() as directory:
        context = client_context(analysis, name, Path(directory), leak)
        build_pdf(context, output)
    return output, analysis


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="kind", required=True)
    sub.add_parser("reference")
    client = sub.add_parser("client")
    client.add_argument("--orders", type=Path, required=True)
    client.add_argument("--name", default="Your store")
    client.add_argument(
        "--output", type=Path, default=REPORTS_DIR / "executive_summary_sample_client.pdf"
    )
    args = parser.parse_args()

    if args.kind == "reference":
        path = build_pdf(reference_context(), REPORTS_DIR / "executive_summary_reference.pdf")
    else:
        path, _ = build_client_report(args.orders, args.name, args.output)
    print(f"[report] wrote {path}")


if __name__ == "__main__":
    main()
