"""Phase 7 runner: the recommended retention action plan, with its assumptions on the label.

Reads the scored customer base written by ``hub.models.train`` and answers the stakeholder's
question in the form they asked it: *I have £5,000 -- who do I contact, and what do I get back?*

Outputs:
    reports/decision.json                 policy comparison, budget plan, sensitivity, A/B design
    reports/target_list.csv               the recommended contact list (customer id, why, value,
                                          and a random hold-out group)
    reports/figures/decision_*.png        profit curve, sensitivity, simulated Qini curves

Usage:
    uv run python -m hub.decision.report [--budget 5000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hub.analytics.data import PROJECT_ROOT
from hub.analytics.segment_report import COLORS, _json_safe
from hub.decision import experiments, holdout, targeting

REPORTS_DIR = PROJECT_ROOT / "reports"
SCORED_PATH = PROJECT_ROOT / "artifacts" / "scored_customers.parquet"
DEFAULT_BUDGET = 5_000.0


REFERENCE_TEST_ID = 20111201
REFERENCE_LIST_DATE = "2011-12-01"


def load_scored(path: Path = SCORED_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `uv run python -m hub.models.train` first.")
    return pd.read_parquet(path)


def _plot_profit_curve(economics: pd.DataFrame, p_churn: np.ndarray, path: Path) -> None:
    profit = economics["expected_profit"].to_numpy()
    by_profit = targeting.profit_curve(profit, np.argsort(-profit, kind="stable"))
    by_risk = targeting.profit_curve(profit, np.argsort(-p_churn, kind="stable"))
    best = int(by_profit["cumulative_profit"].idxmax())
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(
        by_profit["contacted"],
        by_profit["cumulative_profit"] / 1e3,
        color=COLORS[0],
        label="ranked by expected profit",
    )
    ax.plot(
        by_risk["contacted"],
        by_risk["cumulative_profit"] / 1e3,
        color=COLORS[1],
        label="ranked by churn risk",
    )
    ax.axvline(by_profit.loc[best, "contacted"], color="#999999", linestyle="--", linewidth=1)
    ax.annotate(
        f"optimum: {by_profit.loc[best, 'contacted']:,} customers\n"
        f"£{by_profit.loc[best, 'cumulative_profit']:,.0f}",
        (by_profit.loc[best, "contacted"], by_profit.loc[best, "cumulative_profit"] / 1e3),
        xytext=(10, -40),
        textcoords="offset points",
        fontsize=8,
    )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set(
        xlabel="Customers contacted",
        ylabel="Cumulative expected profit (£k)",
        title="Who to contact: the profit curve",
    )
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_sensitivity(table: pd.DataFrame, path: Path) -> None:
    pivot = table.pivot(index="save_rate", columns="discount", values="expected_profit")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    image = ax.imshow(pivot.to_numpy() / 1e3, cmap="Blues", aspect="auto", origin="lower")
    ax.set_xticks(range(len(pivot.columns)), [f"{d:.0%}" for d in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [f"{s:.0%}" for s in pivot.index])
    for (i, j), value in np.ndenumerate(pivot.to_numpy()):
        ax.text(
            j,
            i,
            f"£{value / 1e3:,.0f}k",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if value > pivot.to_numpy().max() * 0.6 else "#222222",
        )
    ax.set(
        xlabel="Discount offered",
        ylabel="Save rate (assumed)",
        title="Optimal campaign profit by assumption",
    )
    fig.colorbar(image, ax=ax, label="£k")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_qini(curves: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for index, (name, curve) in enumerate(curves.items()):
        ax.plot(
            np.concatenate([[0], curve["fraction"]]),
            np.concatenate([[0], curve["incremental_buyers"]]),
            color=COLORS[index],
            label=name,
            linestyle="--" if "oracle" in name or name == "Random" else "-",
        )
    ax.set(
        xlabel="Share of customers treated (ranked)",
        ylabel="Incremental buyers",
        title="SIMULATED: uplift ranking vs churn-risk ranking",
    )
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def target_list(scored: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    chosen = plan.loc[plan["selected"]]
    frame = scored.loc[chosen.index].assign(
        expected_profit=chosen["expected_profit"],
        cash_cost=chosen["cash_cost"],
        profit_per_pound=chosen["profit_per_pound"],
    )
    columns = [
        "customer_id",
        "customer_state",
        "segment",
        "country",
        "p_churn",
        "risk_band",
        "expected_spend_if_active",
        "expected_revenue_90d",
        "recency_days",
        "frequency",
        "net_revenue",
        "expected_profit",
        "cash_cost",
        "profit_per_pound",
    ]
    return (
        frame.loc[:, columns]
        .sort_values("profit_per_pound", ascending=False)
        .reset_index(drop=True)
    )


def run(
    *,
    budget: float = DEFAULT_BUDGET,
    assumptions: targeting.CampaignAssumptions | None = None,
    scored_path: Path = SCORED_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    assumptions = assumptions or targeting.CampaignAssumptions()
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Positions from the economics frames are mapped back onto customers, so the index must be
    # positional whatever order the scored table was written in.
    scored = load_scored(scored_path).reset_index(drop=True)
    p_churn = scored["p_churn"].to_numpy()
    spend = scored["expected_spend_if_active"].to_numpy()
    lapsed = (scored["customer_state"] == "lapsed").to_numpy()

    economics = targeting.expected_profit(p_churn, spend, assumptions, lapsed)
    policies = targeting.compare_policies(p_churn, spend, assumptions, lapsed)
    plan = targeting.allocate_budget(p_churn, spend, assumptions, budget, lapsed)
    sensitivity = targeting.sensitivity(p_churn, spend, assumptions, lapsed=lapsed)
    scenarios = targeting.save_rate_scenarios(scored, assumptions)
    # A fixed seed, so the committed list and its hold-out group are reproducible.
    targets = holdout.assign_groups(
        target_list(scored, plan), test_id=REFERENCE_TEST_ID, list_date=REFERENCE_LIST_DATE
    )
    targets.to_csv(reports_dir / "target_list.csv", index=False, float_format="%.4f")

    selected = plan.loc[plan["selected"]]
    optimal = policies.set_index("policy").loc["Expected profit > 0 (optimal)"]
    naive = policies.set_index("policy").loc["Churn probability > 0.5"]

    # A/B design for the recommended list: hold out a random fifth, the usual compromise
    # between measuring the effect and not forgoing too much of it.
    baseline_buy_rate = (
        float(1.0 - scored.loc[selected.index, "p_churn"].mean()) if len(selected) else 0.5
    )
    n_targets = len(selected)
    holdout_ratio = 4.0  # treated : control
    n_control = int(n_targets / (1 + holdout_ratio))
    detectable = (
        experiments.minimum_detectable_uplift(baseline_buy_rate, n_control, ratio=holdout_ratio)
        if n_control > 10
        else float("nan")
    )

    # The honest reading of the power calculation. A budget-sized list is usually too small to
    # measure a realistic save rate on its own, and saying so up front is what stops a
    # null result from being read as "retention campaigns don't work".
    # The effect the campaign is planned around, in purchase-rate points: the share of the
    # list expected to churn, times the share of those the contact saves.
    rates = targeting.save_rates(len(scored), assumptions, lapsed)
    expected_effect = (
        float((rates[selected.index] * p_churn[selected.index]).mean()) if len(selected) else 0.0
    )
    measurable = bool(np.isfinite(detectable) and detectable <= expected_effect)
    full_list = int((economics["expected_profit"] > 0).sum())
    verdict = (
        f"A {n_targets:,}-customer list with a one-in-five holdout detects an uplift of "
        f"{detectable:.1%} or more, against a planned effect of {expected_effect:.1%}. "
        + (
            "That is within reach of the planning save rate, so a single campaign can measure it."
            if measurable
            else (
                "That is well above the planned effect, so this list alone cannot "
                "measure the save rate. Run the test on the full profitable list "
                f"({full_list:,} customers) or pool several campaigns before trusting a result."
            )
        )
    )

    campaign = experiments.simulate_campaign(scored)
    uplift = experiments.uplift_comparison(campaign)

    _plot_profit_curve(economics, p_churn, figures_dir / "decision_profit_curve.png")
    _plot_sensitivity(sensitivity, figures_dir / "decision_sensitivity.png")
    _plot_qini(uplift["curves"], figures_dir / "decision_uplift_qini.png")

    def by_state(mask: np.ndarray) -> list[dict[str, Any]]:
        frame = pd.DataFrame(
            {
                "customers": np.where(lapsed, "lapsed", "active")[mask],
                "profit": economics["expected_profit"].to_numpy()[mask],
            }
        )
        return (
            frame.groupby("customers")
            .agg(contacted=("profit", "size"), expected_profit=("profit", "sum"))
            .reset_index()
            .to_dict(orient="records")
        )

    optimal_mask = economics["expected_profit"].to_numpy() > 0
    budget_mask = np.zeros(len(scored), dtype=bool)
    budget_mask[selected.index] = True

    segment_mix = (
        targets.groupby("segment")
        .agg(customers=("customer_id", "size"), expected_profit=("expected_profit", "sum"))
        .sort_values("expected_profit", ascending=False)
        .reset_index()
    )

    output = {
        "scored_customers": len(scored),
        "scoring_date": str(pd.Timestamp(scored["snapshot_date"].iloc[0]).date()),
        "assumptions": assumptions.as_dict(),
        "assumption_note": (
            "Save rate, redemption rate, margin and contact cost are planning assumptions, "
            "not model outputs. The A/B design below is how the save rate gets measured."
        ),
        "policies": policies.to_dict(orient="records"),
        "optimal_vs_threshold": {
            "extra_profit": float(optimal["expected_profit"] - naive["expected_profit"]),
            "fewer_contacts": int(naive["contacted"] - optimal["contacted"]),
        },
        "budget_plan": {
            "budget": budget,
            "contacted": int(len(selected)),
            "cash_cost": float(selected["cash_cost"].sum()),
            "expected_profit": float(selected["expected_profit"].sum()),
            "expected_saved_revenue": float(selected["expected_saved_revenue"].sum()),
            "roi": float(selected["expected_profit"].sum() / selected["cash_cost"].sum())
            if len(selected)
            else float("nan"),
            "segment_mix": segment_mix.to_dict(orient="records"),
            "by_state": by_state(budget_mask),
            "budget_binding": bool(len(selected) < int((economics["expected_profit"] > 0).sum())),
        },
        "optimal_by_state": by_state(optimal_mask),
        "save_rate_scenarios": scenarios.to_dict(orient="records"),
        "sensitivity": sensitivity.to_dict(orient="records"),
        "experiment": {
            "verdict": verdict,
            "planned_effect": expected_effect,
            "measurable_with_budget_list": measurable,
            "full_list_minimum_detectable_uplift": experiments.minimum_detectable_uplift(
                baseline_buy_rate, int(full_list / (1 + holdout_ratio)), ratio=holdout_ratio
            ),
            "design": (
                "Randomised holdout: 4 treated for every 1 control, "
                "90-day repurchase as the outcome."
            ),
            "targets": n_targets,
            "control_size": n_control,
            "baseline_buy_rate": baseline_buy_rate,
            "minimum_detectable_uplift": detectable,
            "power_table_equal_split": experiments.power_table(baseline_buy_rate).to_dict(
                orient="records"
            ),
            "power_table_4_to_1": experiments.power_table(
                baseline_buy_rate, ratio=holdout_ratio
            ).to_dict(orient="records"),
        },
        "uplift_simulation": {key: value for key, value in uplift.items() if key != "curves"},
    }
    output = _json_safe(output)
    (reports_dir / "decision.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    args = parser.parse_args()
    output = run(budget=args.budget)
    plan = output["budget_plan"]
    print("[decision] policies on", f"{output['scored_customers']:,}", "scored customers:")
    for row in output["policies"]:
        print(
            f"  {row['policy']:<32} contact {row['contacted']:>5,}  "
            f"expected profit £{row['expected_profit']:>10,.0f}  ROI {row['roi']:.2f}"
        )
    print(
        f"[decision] £{plan['budget']:,.0f} budget -> contact {plan['contacted']:,} customers, "
        f"expected profit £{plan['expected_profit']:,.0f} on £{plan['cash_cost']:,.0f} cash "
        f"(ROI {plan['roi']:.2f})"
    )
    experiment = output["experiment"]
    print(f"[decision] {experiment['verdict']}")


if __name__ == "__main__":
    main()
