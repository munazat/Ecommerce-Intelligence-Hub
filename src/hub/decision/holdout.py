"""Hold-out groups on every contact list, and reading the result afterwards.

A list is split at random into ``contact`` and ``hold out``. The store contacts only the first
group. Some weeks later, a fresh order export shows what each group bought; the difference
between the groups is what the campaign caused, because chance alone decided who was in which.

The split is stratified by customer state (active or lapsed) so both groups hold the same mix,
and it is reproducible: the seed is written into the list as ``test_id`` and customers are
sorted by key before shuffling, so the same list and seed always give the same groups.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CONTACT = "contact"
HOLD_OUT = "hold out"
DEFAULT_HOLD_OUT_SHARE = 0.2
DEFAULT_WINDOW_DAYS = 30
Z_95 = 1.959964
Z_POWER_80 = 0.841621


def key_column(frame: pd.DataFrame) -> str:
    """The column that identifies a customer across exports: the store's own key if present."""
    return "customer_key" if "customer_key" in frame else "customer_id"


def normalise_keys(keys: pd.Series) -> pd.Series:
    """Make keys from different files comparable: case, spaces, a spreadsheet-safety quote and
    a trailing ``.0`` on numeric ids are ignored."""
    text = keys.astype(str).str.strip().str.lower().str.lstrip("'")
    return text.str.replace(r"^(\d+)\.0+$", r"\1", regex=True)


def new_test_id(rng: np.random.Generator | None = None) -> int:
    rng = rng or np.random.default_rng()
    return int(rng.integers(100_000, 1_000_000))


def assign_groups(
    customers: pd.DataFrame,
    *,
    hold_out_share: float = DEFAULT_HOLD_OUT_SHARE,
    test_id: int | None = None,
    list_date: pd.Timestamp | str | None = None,
    strata: str | None = "customer_state",
) -> pd.DataFrame:
    """Return the list with ``group``, ``test_id`` and ``list_date`` columns added.

    In each stratum, ``round(n * hold_out_share)`` customers are held out, so the share is
    exact rather than approximate.
    """
    if not 0.0 < hold_out_share < 1.0:
        raise ValueError("hold_out_share must be between 0 and 1.")
    test_id = new_test_id() if test_id is None else int(test_id)
    out = customers.copy()
    key = key_column(out)
    order = out[key].astype(str).sort_values(kind="stable").index
    rng = np.random.default_rng(test_id)
    group = pd.Series(CONTACT, index=out.index, dtype=object)
    stratum = (
        out[strata].astype(str) if strata and strata in out else pd.Series("all", index=out.index)
    )
    for value in sorted(stratum.unique()):
        members = [index for index in order if stratum.loc[index] == value]
        held = round(len(members) * hold_out_share)
        if held:
            chosen = rng.choice(len(members), size=held, replace=False)
            group.loc[[members[i] for i in chosen]] = HOLD_OUT
    out["group"] = group
    out["test_id"] = test_id
    out["list_date"] = pd.Timestamp(list_date or pd.Timestamp.today()).normalize()
    return out


# --------------------------------------------------------------------------------------
# Reading the result
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupOutcome:
    customers: int
    buyers: int
    orders: int
    revenue: float
    discounts: float

    @property
    def buy_rate(self) -> float:
        return self.buyers / self.customers if self.customers else float("nan")

    @property
    def revenue_per_customer(self) -> float:
        return self.revenue / self.customers if self.customers else float("nan")


@dataclass(frozen=True)
class TestResult:
    test_id: int | None
    start: pd.Timestamp
    end: pd.Timestamp
    contact: GroupOutcome
    hold_out: GroupOutcome
    extra_buy_rate: float
    extra_buy_rate_ci: tuple[float, float]
    extra_orders: float
    extra_revenue: float
    extra_profit: float
    extra_profit_ci: tuple[float, float]
    p_value: float
    customers_needed: int | None
    discounts_assumed: bool
    notes: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        low, high = self.extra_profit_ci
        if low > 0:
            return "made money"
        if high < 0:
            return "lost money"
        return "not clear yet"


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Difference of means and its standard error."""
    diff = float(a.mean() - b.mean())
    se = (
        math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        if min(len(a), len(b)) > 1
        else float("inf")
    )
    return diff, se


def read_result(  # noqa: PLR0913, PLR0914 - one figure per argument, each named
    contact_list: pd.DataFrame,
    later_orders: pd.DataFrame,
    *,
    margin: float,
    contact_cost: float,
    voucher_value: float = 0.0,
    window_days: int = DEFAULT_WINDOW_DAYS,
    start: pd.Timestamp | str | None = None,
) -> TestResult:
    """Compare what the contacted and held-out customers bought after the list was made.

    ``later_orders`` holds one row per order with ``customer_key`` (or ``customer_id``),
    ``invoice_date``, ``order_value`` and, when the export has it, ``discount_amount``.
    Revenue is taken before discounts, so a discount is counted once, as a cost.
    """
    if "group" not in contact_list:
        raise ValueError("This list has no 'group' column, so it was not set up as a test.")
    groups = contact_list["group"].astype(str).str.strip().str.lower()
    if not {CONTACT, HOLD_OUT} <= set(groups):
        raise ValueError("The list needs both a 'contact' and a 'hold out' group.")
    key = key_column(contact_list)
    # The later export's own key (email, phone or id as written) is preferred: its integer
    # customer ids are renumbered for every file.
    later_key = "customer_key" if "customer_key" in later_orders else key
    if later_key not in later_orders:
        raise ValueError(f"The later orders have no '{key}' column to match customers on.")

    if start is None:
        start = (
            pd.to_datetime(contact_list["list_date"]).min()
            if "list_date" in contact_list
            else later_orders["invoice_date"].min()
        )
    start = pd.Timestamp(start).normalize()
    end = start + pd.Timedelta(days=window_days)
    notes: list[str] = []
    last_order = later_orders["invoice_date"].max()
    if last_order < end - pd.Timedelta(days=1):
        notes.append(
            f"The export ends on {last_order:%d %b %Y}, before the {window_days}-day window "
            f"closes on {end:%d %b %Y}; results cover only the days it includes."
        )

    window = later_orders.loc[
        (later_orders["invoice_date"] >= start) & (later_orders["invoice_date"] < end)
    ].copy()
    has_discounts = "discount_amount" in window and window["discount_amount"].fillna(0).gt(0).any()
    window["discount_amount"] = (
        window["discount_amount"].fillna(0.0) if "discount_amount" in window else 0.0
    )
    window["gross"] = window["order_value"] + window["discount_amount"]
    window["key"] = normalise_keys(window[later_key])
    per_customer = window.groupby("key").agg(
        orders=("order_value", "size"), gross=("gross", "sum"), discount=("discount_amount", "sum")
    )

    members = pd.DataFrame({"key": normalise_keys(contact_list[key]), "group": groups.to_numpy()})
    members = members.drop_duplicates("key").join(per_customer, on="key").fillna(0.0)
    contacted = members["group"] == CONTACT
    if not has_discounts and voucher_value > 0:
        # No discount data: assume every contacted buyer used the voucher (a cautious cost).
        members.loc[contacted, "discount"] = members.loc[contacted, "gross"] * voucher_value
    members["profit"] = margin * members["gross"] - members["discount"]
    members.loc[contacted, "profit"] -= contact_cost

    def outcome(mask: pd.Series) -> GroupOutcome:
        part = members.loc[mask]
        return GroupOutcome(
            customers=len(part),
            buyers=int((part["orders"] > 0).sum()),
            orders=int(part["orders"].sum()),
            revenue=float(part["gross"].sum()),
            discounts=float(part["discount"].sum()),
        )

    treated, held = outcome(contacted), outcome(~contacted)
    n = treated.customers

    # Buy rate: two-proportion difference with an unpooled interval and a pooled test.
    p1, p0 = treated.buy_rate, held.buy_rate
    rate_diff = p1 - p0
    se_rate = math.sqrt(p1 * (1 - p1) / n + p0 * (1 - p0) / held.customers)
    pooled = (treated.buyers + held.buyers) / (n + held.customers)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / held.customers))
    p_value = 2 * (1 - _normal_cdf(abs(rate_diff) / se_pooled)) if se_pooled > 0 else 1.0

    # Profit per customer: Welch difference of means, scaled to the contacted group.
    profit_diff, se_profit = _welch(
        members.loc[contacted, "profit"].to_numpy(), members.loc[~contacted, "profit"].to_numpy()
    )
    needed = None
    if profit_diff != 0 and math.isfinite(se_profit):
        variance = members["profit"].var(ddof=1)
        needed = math.ceil(2 * (Z_95 + Z_POWER_80) ** 2 * variance / profit_diff**2)

    orders_diff = treated.orders / n - held.orders / held.customers
    revenue_diff = treated.revenue_per_customer - held.revenue_per_customer
    if not has_discounts and voucher_value > 0:
        notes.append(
            "The export has no discount amounts, so every contacted buyer is assumed to have "
            f"used the {voucher_value:.0%} voucher. Profit is a cautious figure."
        )
    return TestResult(
        test_id=int(contact_list["test_id"].iloc[0]) if "test_id" in contact_list else None,
        start=start,
        end=end,
        contact=treated,
        hold_out=held,
        extra_buy_rate=rate_diff,
        extra_buy_rate_ci=(rate_diff - Z_95 * se_rate, rate_diff + Z_95 * se_rate),
        extra_orders=orders_diff * n,
        extra_revenue=revenue_diff * n,
        extra_profit=profit_diff * n,
        extra_profit_ci=(
            (profit_diff - Z_95 * se_profit) * n,
            (profit_diff + Z_95 * se_profit) * n,
        ),
        p_value=p_value,
        customers_needed=needed,
        discounts_assumed=not has_discounts and voucher_value > 0,
        notes=notes,
    )


def later_orders_from(standard) -> pd.DataFrame:  # noqa: ANN001 - StandardisedOrders
    """One row per order from a standardised export, keyed by the store's own customer key."""
    orders = standard.orders.copy()
    orders["customer_key"] = orders["customer_id"].map(standard.customer_keys)
    return orders


def explain(result: TestResult, money) -> list[str]:  # noqa: ANN001 - a formatter callable
    """Plain-language reading of a test, for the page."""
    low, high = result.extra_profit_ci
    lines = [
        f"Between {result.start:%d %b} and {result.end:%d %b %Y}, "
        f"{result.contact.buy_rate:.1%} of contacted customers bought, against "
        f"{result.hold_out.buy_rate:.1%} of those held out.",
        f"The campaign brought about {result.extra_orders:,.0f} extra orders and "
        f"{money(result.extra_revenue)} extra revenue; after margin, discounts and contact "
        f"costs that is {money(result.extra_profit)} (95% range {money(low)} to {money(high)}).",
    ]
    if result.verdict == "made money":
        lines.append("The whole range is above zero: the campaign paid for itself.")
    elif result.verdict == "lost money":
        lines.append("The whole range is below zero: the campaign cost more than it brought.")
    else:
        need = (
            f" About {result.customers_needed:,} customers per group would be needed to tell "
            "an effect this size from chance."
            if result.customers_needed
            else ""
        )
        lines.append("The range covers zero, so chance could explain the difference." + need)
    return lines + result.notes
