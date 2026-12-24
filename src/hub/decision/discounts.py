"""Discount Leak Check: where did the store's discounts go?

Every discounted order is put in one of three groups, using only what happened before it:

* **First order**: the customer had never bought before. A discount here is the usual
  welcome offer.
* **Already buying**: the customer's previous order was within ``active_days`` days. These
  customers were buying anyway, so the discount most likely paid for an order that would have
  happened at full price. This is the leak.
* **Came back**: the previous order was longer ago. The discount may have won the customer
  back.

The check describes where the money went; it does not prove what a discount caused. Only a
test with a random hold-out group can show that, which is why the leak check points to one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ACTIVE_DAYS = 90
GROUPS = ("first order", "already buying", "came back")


@dataclass(frozen=True)
class DiscountLeak:
    orders: int
    discounted_orders: int
    revenue: float
    discount_total: float
    by_group: pd.DataFrame
    by_code: pd.DataFrame
    leak: float
    leak_full_price_buyers: float
    active_days: int

    @property
    def discounted_share(self) -> float:
        return self.discounted_orders / self.orders if self.orders else 0.0

    @property
    def discount_rate(self) -> float:
        """Discounts as a share of what the orders would have cost before them."""
        before = self.revenue + self.discount_total
        return self.discount_total / before if before > 0 else 0.0

    @property
    def leak_share(self) -> float:
        return self.leak / self.discount_total if self.discount_total > 0 else 0.0


def classify(orders: pd.DataFrame, active_days: int = ACTIVE_DAYS) -> pd.DataFrame:
    """Add each order's group and whether its customer had paid full price before."""
    frame = orders.sort_values(["customer_id", "invoice_date"], kind="stable").copy()
    frame["discount_amount"] = frame["discount_amount"].fillna(0.0).astype(float)
    frame["discounted"] = (frame["discount_amount"] > 0) | frame["discount_code"].notna()
    by_customer = frame.groupby("customer_id", sort=False)
    previous = by_customer["invoice_date"].shift()
    gap = (frame["invoice_date"] - previous).dt.days
    frame["days_since_previous"] = gap
    frame["group"] = np.select(
        [previous.isna(), gap <= active_days], ["first order", "already buying"], "came back"
    )
    full_price = (~frame["discounted"]).astype(int)
    frame["paid_full_price_before"] = (
        full_price.groupby(frame["customer_id"]).cumsum() - full_price
    ) > 0
    return frame.sort_index()


def leak_check(orders: pd.DataFrame, active_days: int = ACTIVE_DAYS) -> DiscountLeak | None:
    """Summarise discounts by group and by code; ``None`` when the file records no discounts."""
    if orders is None or orders.empty:
        return None
    frame = classify(orders, active_days)
    discounted = frame.loc[frame["discounted"]]
    if discounted.empty:
        return None

    total = float(discounted["discount_amount"].sum())
    grouped = discounted.groupby("group")
    by_group = (
        pd.DataFrame(
            {
                "orders": grouped.size(),
                "discount": grouped["discount_amount"].sum(),
                "order_value": grouped["order_value"].sum(),
            }
        )
        .reindex(GROUPS)
        .fillna(0.0)
    )
    by_group["orders"] = by_group["orders"].astype(int)
    by_group["share_of_discount"] = by_group["discount"] / total if total > 0 else 0.0
    by_group.index.name = "group"

    leaking = discounted["group"] == "already buying"
    codes = discounted.assign(
        code=discounted["discount_code"].fillna("(no code)"),
        leak=discounted["discount_amount"].where(leaking, 0.0),
        first=(discounted["group"] == "first order").astype(int),
    ).groupby("code")
    by_code = pd.DataFrame(
        {
            "orders": codes.size(),
            "discount": codes["discount_amount"].sum(),
            "already_buying_share": codes["leak"].sum()
            / codes["discount_amount"].sum().replace(0.0, np.nan),
            "first_order_share": codes["first"].mean(),
        }
    ).sort_values("discount", ascending=False)
    by_code.index.name = "code"

    leak_rows = discounted.loc[leaking]
    return DiscountLeak(
        orders=len(frame),
        discounted_orders=len(discounted),
        revenue=float(frame["order_value"].sum()),
        discount_total=total,
        by_group=by_group,
        by_code=by_code,
        leak=float(leak_rows["discount_amount"].sum()),
        leak_full_price_buyers=float(
            leak_rows.loc[leak_rows["paid_full_price_before"], "discount_amount"].sum()
        ),
        active_days=active_days,
    )


def summary(result: DiscountLeak, money) -> list[str]:  # noqa: ANN001 - a formatter callable
    """Plain-language findings for the page and the brief."""
    lines = [
        f"{result.discounted_orders:,} of {result.orders:,} orders "
        f"({result.discounted_share:.0%}) used a discount, worth {money(result.discount_total)} "
        f"in total ({result.discount_rate:.1%} of the price before discounts).",
        f"{money(result.leak)} ({result.leak_share:.0%} of all discounts) went to customers "
        f"who had already ordered in the previous {result.active_days} days.",
    ]
    if result.leak_full_price_buyers > 0:
        lines.append(
            f"{money(result.leak_full_price_buyers)} of that went to customers who had paid "
            "full price before, so they were buying without a code."
        )
    lines.append(
        "This shows where the discounts went, not what they caused. Send the next code to a "
        "random half of a list and compare the halves to find out."
    )
    return lines
