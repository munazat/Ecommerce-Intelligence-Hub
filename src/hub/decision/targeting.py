"""Expected-profit targeting: the step where a churn score becomes a list of people to call.

A churn probability on its own tells a retention team who is likely to leave. It does not tell
them whom to contact, because contacting costs money, discounts are given away to customers
who would have bought anyway, and saving a £40-a-quarter customer is not worth a £5 call. This
module puts all of that in one formula and optimises against it.

For one customer, a campaign contact is worth::

    E[profit] =   p_churn       x save_rate        x spend x (margin - discount)   # saved
                - (1 - p_churn) x redemption_rate  x spend x discount              # subsidised
                - contact_cost

* ``p_churn`` -- calibrated probability of no order in the next 90 days (the churn model).
* ``spend`` -- expected 90-day spend *if* the customer buys (the hurdle model's second stage).
* ``save_rate`` -- share of would-be churners the contact turns into buyers. **An assumption**,
  not a model output: nothing in observational data identifies it. It is the number the A/B
  test in ``hub.decision.experiments`` exists to measure, and every result here is reported
  across a range of it.
* ``redemption_rate`` -- share of customers who would have bought anyway but use the discount.
  This is the cost that "target everyone at risk" plans leave out, and it is why the optimal
  list is shorter than the at-risk list.

Every assumption lives in ``CampaignAssumptions`` with its default and the reason for it, and
every output carries the assumptions it was computed under.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CampaignAssumptions:
    """Economics of one retention campaign. Defaults are stated, not discovered.

    * ``margin`` 0.40 -- gross margin on giftware and homewares typically runs 35-50%; the low
      end is used so expected profits are not flattered.
    * ``discount`` 0.10 -- a 10% voucher on the next order.
    * ``contact_cost`` £3.00 -- a personalised email plus a share of account-manager time for
      the wholesale-heavy customer base; a printed mailer would be closer to £1.50.
    * ``save_rate`` 0.15 -- 15% of would-be churners retained. Published retention-campaign
      uplifts mostly fall between 5% and 20%; this is a planning number to be replaced by the
      measured uplift from the first test.
    * ``lapsed_save_rate`` 0.05 -- for customers silent more than 90 days. Winning back a
      customer who has already gone is harder than keeping one who is drifting; the segment
      plays in ``hub.models.segmentation`` assume 0.5-4% for lapsed and cooling groups. A third
      of the active rate keeps the two in proportion; like ``save_rate``, it is a planning
      number for the first test to replace.
    * ``redemption_rate`` 0.30 -- 30% of customers who would have bought anyway redeem the
      voucher.
    """

    margin: float = 0.40
    discount: float = 0.10
    contact_cost: float = 3.00
    save_rate: float = 0.15
    redemption_rate: float = 0.30
    lapsed_save_rate: float = 0.05

    def __post_init__(self) -> None:
        for name in ("margin", "discount", "save_rate", "redemption_rate", "lapsed_save_rate"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value}.")
        if self.contact_cost < 0:
            raise ValueError("contact_cost cannot be negative.")
        if self.discount >= self.margin:
            raise ValueError("A discount at or above the margin loses money on every save.")

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def save_rates(
    size: int, assumptions: CampaignAssumptions, lapsed: np.ndarray | None = None
) -> np.ndarray:
    """Per-customer save rate: the lapsed rate for customers silent more than 90 days."""
    if lapsed is None:
        return np.full(size, assumptions.save_rate)
    return np.where(np.asarray(lapsed, dtype=bool), assumptions.lapsed_save_rate,
                    assumptions.save_rate)  # fmt: skip


def expected_profit(
    p_churn: np.ndarray,
    spend: np.ndarray,
    assumptions: CampaignAssumptions,
    lapsed: np.ndarray | None = None,
) -> pd.DataFrame:
    """Per-customer expected value of contacting them, decomposed so each term is auditable.

    ``lapsed`` marks customers silent more than 90 days, who are planned at the lower
    ``lapsed_save_rate``.
    """
    p = np.clip(np.asarray(p_churn, dtype=float), 0.0, 1.0)
    value = np.clip(np.asarray(spend, dtype=float), 0.0, None)
    a = assumptions
    rate = save_rates(p.size, a, lapsed)
    saved = p * rate * value * (a.margin - a.discount)
    subsidy = (1.0 - p) * a.redemption_rate * value * a.discount
    # Cash out of the budget: the contact itself plus every voucher expected to be redeemed,
    # by saved customers and by customers who would have bought anyway.
    cash_cost = a.contact_cost + (p * rate + (1.0 - p) * a.redemption_rate) * value * a.discount
    return pd.DataFrame(
        {
            "saved_margin": saved,
            "subsidy_cost": subsidy,
            "contact_cost": np.full(p.shape, a.contact_cost),
            "expected_profit": saved - subsidy - a.contact_cost,
            "cash_cost": cash_cost,
            "expected_saved_revenue": p * rate * value,
        }
    )


def profit_curve(profit: np.ndarray, order: np.ndarray) -> pd.DataFrame:
    """Cumulative expected profit when contacting customers in ``order``, one at a time."""
    ranked = np.asarray(profit, dtype=float)[order]
    return pd.DataFrame(
        {
            "contacted": np.arange(1, ranked.size + 1),
            "cumulative_profit": np.cumsum(ranked),
        }
    )


@dataclass(frozen=True)
class PolicyResult:
    policy: str
    contacted: int
    expected_profit: float
    cash_cost: float
    expected_saved_revenue: float

    @property
    def roi(self) -> float:
        return self.expected_profit / self.cash_cost if self.cash_cost > 0 else float("nan")

    def as_dict(self) -> dict[str, float | int | str]:
        return {**asdict(self), "roi": self.roi}


def _summarise(name: str, mask: np.ndarray, economics: pd.DataFrame) -> PolicyResult:
    chosen = economics.loc[mask]
    return PolicyResult(
        policy=name,
        contacted=int(mask.sum()),
        expected_profit=float(chosen["expected_profit"].sum()),
        cash_cost=float(chosen["cash_cost"].sum()),
        expected_saved_revenue=float(chosen["expected_saved_revenue"].sum()),
    )


def compare_policies(
    p_churn: np.ndarray,
    spend: np.ndarray,
    assumptions: CampaignAssumptions,
    lapsed: np.ndarray | None = None,
) -> pd.DataFrame:
    """The optimiser against the rules a team would otherwise use, on the same customers.

    * contact everyone;
    * contact everyone with churn probability above 0.5 (the default classifier threshold);
    * contact the top 20% by churn probability;
    * contact every customer with positive expected profit (the optimum: a customer belongs on
      the list exactly when contacting them is worth more than it costs).
    """
    economics = expected_profit(p_churn, spend, assumptions, lapsed)
    p = np.asarray(p_churn, dtype=float)
    top = np.zeros(p.size, dtype=bool)
    top[np.argsort(-p, kind="stable")[: int(np.ceil(p.size * 0.2))]] = True
    policies = [
        _summarise("Contact everyone", np.ones(p.size, dtype=bool), economics),
        _summarise("Churn probability > 0.5", p > 0.5, economics),
        _summarise("Top 20% by churn risk", top, economics),
        _summarise(
            "Expected profit > 0 (optimal)", economics["expected_profit"].to_numpy() > 0, economics
        ),
    ]
    return pd.DataFrame([policy.as_dict() for policy in policies])


def allocate_budget(
    p_churn: np.ndarray,
    spend: np.ndarray,
    assumptions: CampaignAssumptions,
    budget: float,
    lapsed: np.ndarray | None = None,
) -> pd.DataFrame:
    """Who to contact with a fixed cash budget, and what it is expected to return.

    Customers are taken in order of expected profit per pound of cash cost -- the greedy
    solution to the knapsack problem, which is near-optimal when every item is small relative
    to the budget, as single contacts are -- and only while expected profit stays positive.
    Returns the full ranked frame with a ``selected`` flag and running totals.
    """
    if budget < 0:
        raise ValueError("budget cannot be negative.")
    economics = expected_profit(p_churn, spend, assumptions, lapsed)
    ratio = economics["expected_profit"] / economics["cash_cost"].where(economics["cash_cost"] > 0)
    ranked = economics.assign(profit_per_pound=ratio).sort_values(
        "profit_per_pound", ascending=False, kind="stable"
    )
    positive = ranked["expected_profit"] > 0
    running_cost = ranked["cash_cost"].where(positive, 0.0).cumsum()
    ranked["selected"] = positive & (running_cost <= budget)
    ranked["running_cash_cost"] = ranked["cash_cost"].where(ranked["selected"], 0.0).cumsum()
    ranked["running_profit"] = ranked["expected_profit"].where(ranked["selected"], 0.0).cumsum()
    return ranked


def sensitivity(
    p_churn: np.ndarray,
    spend: np.ndarray,
    assumptions: CampaignAssumptions,
    *,
    save_rates: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20),
    discounts: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
    lapsed: np.ndarray | None = None,
) -> pd.DataFrame:
    """Optimal-policy profit and list size across the two assumptions that matter most.

    ``save_rate`` is the active customers' rate; the lapsed rate moves with it in the same
    proportion as in ``assumptions``.
    """
    ratio = assumptions.lapsed_save_rate / assumptions.save_rate if assumptions.save_rate else 0
    rows = []
    for save_rate in save_rates:
        for discount in discounts:
            if discount >= assumptions.margin:
                continue
            scenario = replace(
                assumptions,
                save_rate=save_rate,
                lapsed_save_rate=min(save_rate * ratio, 1.0),
                discount=discount,
            )
            economics = expected_profit(p_churn, spend, scenario, lapsed)
            chosen = economics["expected_profit"] > 0
            rows.append(
                {
                    "save_rate": save_rate,
                    "discount": discount,
                    "contacted": int(chosen.sum()),
                    "expected_profit": float(economics.loc[chosen, "expected_profit"].sum()),
                    "cash_cost": float(economics.loc[chosen, "cash_cost"].sum()),
                }
            )
    return pd.DataFrame(rows)


def break_even_save_rate(p_churn: float, spend: float, assumptions: CampaignAssumptions) -> float:
    """The save rate at which contacting this customer stops losing money.

    Useful in the Customer 360 view: "this account is worth a call if more than 4% of
    customers like them can be won back" is a sentence a sales lead can sanity-check.
    """
    a = assumptions
    gain_per_save = p_churn * spend * (a.margin - a.discount)
    if gain_per_save <= 0:
        return float("inf")
    fixed = (1.0 - p_churn) * a.redemption_rate * spend * a.discount + a.contact_cost
    return float(fixed / gain_per_save)


def list_break_even_save_rate(
    p_churn: np.ndarray,
    spend: np.ndarray,
    assumptions: CampaignAssumptions,
    chosen: np.ndarray | None = None,
) -> float:
    """The save rate at which a whole contact list stops losing money.

    Profit is linear in the save rate, so the break-even is the list's fixed costs (contacts
    and vouchers to customers who would have bought anyway) over its gain per point of save
    rate. "This list pays if more than 6% of at-risk customers come back" is the sentence to
    put in front of a buyer instead of one hopeful profit figure. Returns ``inf`` for an empty
    list or one that cannot pay back.
    """
    p = np.clip(np.asarray(p_churn, dtype=float), 0.0, 1.0)
    value = np.clip(np.asarray(spend, dtype=float), 0.0, None)
    mask = np.ones(p.size, dtype=bool) if chosen is None else np.asarray(chosen, dtype=bool)
    if not mask.any():
        return float("inf")
    a = assumptions
    gain = float((p[mask] * value[mask] * (a.margin - a.discount)).sum())
    fixed = float(((1.0 - p[mask]) * a.redemption_rate * value[mask] * a.discount).sum())
    fixed += a.contact_cost * int(mask.sum())
    return fixed / gain if gain > 0 else float("inf")


SCENARIO_SAVE_RATES = (0.05, 0.10, 0.15)


def save_rate_scenarios(
    customers: pd.DataFrame,
    assumptions: CampaignAssumptions,
    save_rates: tuple[float, ...] = SCENARIO_SAVE_RATES,
) -> pd.DataFrame:
    """Contacts and profit at several save rates, for active and lapsed customers separately.

    The save rate is the one number no historical data can supply, so no plan is shown as a
    single profit figure. Each row is one group (active, lapsed, all); ``planned_*`` is the
    list chosen under the planning assumptions and the save rate at which that list breaks
    even; ``profit_at_X`` re-chooses the list as if X of at-risk customers in the group came
    back.

    ``customers`` needs ``p_churn``, ``expected_spend_if_active`` and ``customer_state``.
    """
    lapsed_all = (customers["customer_state"] == "lapsed").to_numpy()
    rows = []
    for state in ("active", "lapsed", "all"):
        mask = np.ones(len(customers), dtype=bool) if state == "all" else (
            lapsed_all if state == "lapsed" else ~lapsed_all
        )  # fmt: skip
        p = customers["p_churn"].to_numpy()[mask]
        spend = customers["expected_spend_if_active"].to_numpy()[mask]
        lapsed = lapsed_all[mask]
        planned_economics = expected_profit(p, spend, assumptions, lapsed)
        planned = planned_economics["expected_profit"].to_numpy() > 0
        row: dict[str, object] = {
            "customers": state,
            "scored": int(mask.sum()),
            "planned_contacts": int(planned.sum()),
            "planned_profit": float(planned_economics.loc[planned, "expected_profit"].sum()),
            "break_even_save_rate": list_break_even_save_rate(p, spend, assumptions, planned),
        }
        for rate in save_rates:
            scenario = replace(assumptions, save_rate=rate, lapsed_save_rate=rate)
            economics = expected_profit(p, spend, scenario)
            chosen = economics["expected_profit"].to_numpy() > 0
            row[f"contacts_at_{rate:.0%}"] = int(chosen.sum())
            row[f"profit_at_{rate:.0%}"] = float(economics.loc[chosen, "expected_profit"].sum())
            row[f"planned_list_profit_at_{rate:.0%}"] = float(
                economics.loc[planned, "expected_profit"].sum()
            )
        rows.append(row)
    return pd.DataFrame(rows)
