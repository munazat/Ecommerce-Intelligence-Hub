"""Request and response contracts for the scoring API.

Field constraints here are the API's data contract: a request that violates them is rejected
with a 422 naming the field, rather than producing a score from impossible inputs. The checks
mirror the warehouse's pandera contracts (``hub.validation``) so a customer that could not
exist in the training data cannot be scored either.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CustomerFeatures(BaseModel):
    """A customer's history summarised as of a date -- the snapshot row, minus labels."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "customer_id": 12748,
                "recency_days": 45,
                "tenure_days": 620,
                "frequency": 18,
                "invoice_count": 20,
                "monetary": 410.5,
                "line_count": 640,
                "distinct_products": 210,
                "active_days": 18,
                "units": 5200,
                "net_revenue": 7210.0,
                "gross_revenue": 7389.0,
                "return_rate": 0.02,
                "avg_days_between_orders": 32.0,
                "snapshot_date": "2011-12-01",
            }
        }
    )

    customer_id: int | None = Field(default=None, description="Optional; echoed back.")
    recency_days: int = Field(ge=0, description="Days since the last order.")
    tenure_days: int = Field(ge=0, description="Days since the first order.")
    frequency: int = Field(ge=1, description="Purchase orders (refunds excluded).")
    invoice_count: int = Field(ge=1, description="Invoices including refunds.")
    monetary: float = Field(gt=0, description="Average order value.")
    line_count: int = Field(ge=1)
    distinct_products: int = Field(ge=0)
    active_days: int = Field(ge=1)
    units: float
    net_revenue: float
    gross_revenue: float = Field(gt=0)
    return_rate: float = Field(ge=0, le=1)
    avg_days_between_orders: float | None = Field(
        default=None, ge=0, description="Null for single-purchase customers."
    )
    snapshot_date: date | None = Field(
        default=None, description="As-of date; defaults to the model's scoring date."
    )

    @model_validator(mode="after")
    def _consistent(self) -> CustomerFeatures:
        if self.recency_days > self.tenure_days:
            raise ValueError("recency_days cannot exceed tenure_days.")
        if self.invoice_count < self.frequency:
            raise ValueError("invoice_count cannot be smaller than frequency.")
        if self.frequency > 1 and self.avg_days_between_orders is None:
            raise ValueError("avg_days_between_orders is required when frequency > 1.")
        return self


class OrderLine(BaseModel):
    invoice_no: str
    invoice_date: datetime
    quantity: float
    revenue: float
    stock_code: str = "ITEM"
    is_refund: bool = False


class TransactionsRequest(BaseModel):
    """Score one customer straight from their order lines."""

    customer_id: int | None = None
    as_of: datetime | None = Field(
        default=None, description="Defaults to the day after the last line."
    )
    lines: list[OrderLine] = Field(min_length=1)


class Driver(BaseModel):
    feature: str
    value: float | None
    contribution: float
    direction: Literal["raises", "lowers"]
    sentence: str


class Score(BaseModel):
    customer_id: int | None
    p_churn: float = Field(description="Probability of no order in the next 90 days.")
    customer_state: Literal["active", "lapsed"] = Field(
        description="Active: bought in the last 90 days, scored by the churn model. Lapsed: "
        "silent longer, scored by BG/NBD."
    )
    risk_band: Literal["low", "medium", "high"]
    expected_revenue_90d: float = Field(
        description="Hurdle model: P(buys) x E[spend | buys], scaled by the share of past "
        "orders the customer kept (net of refunds and cancellations)."
    )
    expected_spend_if_active: float
    clv_bgnbd_90d: float = Field(description="BG/NBD x Gamma-Gamma 90-day value.")
    p_alive: float
    expected_purchases_90d: float
    segment: str
    expected_campaign_profit: float = Field(
        description="Expected profit of a retention contact under the default assumptions."
    )
    break_even_save_rate: float | None
    drivers: list[Driver]


class BatchRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=10_000)


class BatchResponse(BaseModel):
    model_version: str
    scores: list[Score]


class CampaignRequest(BaseModel):
    budget: float = Field(default=5000.0, ge=0)
    margin: float = Field(default=0.40, gt=0, le=1)
    discount: float = Field(default=0.10, ge=0, lt=1)
    contact_cost: float = Field(default=3.0, ge=0)
    save_rate: float = Field(default=0.15, ge=0, le=1)
    redemption_rate: float = Field(default=0.30, ge=0, le=1)
    limit: int = Field(default=50, ge=1, le=5000, description="Rows of the target list to return.")


class CampaignTarget(BaseModel):
    customer_id: int
    segment: str
    p_churn: float
    expected_spend_if_active: float
    expected_profit: float
    cash_cost: float


class CampaignResponse(BaseModel):
    assumptions: dict[str, float]
    contacted: int
    cash_cost: float
    expected_profit: float
    expected_saved_revenue: float
    roi: float | None
    targets: list[CampaignTarget]


class Health(BaseModel):
    status: Literal["ok"]
    model_version: str
    scoring_date: str
    customers_scored: int
