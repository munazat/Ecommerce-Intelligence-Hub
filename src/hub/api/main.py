"""The scoring service: churn risk, 90-day value, segment and reasons, over HTTP.

Run locally:
    uv run uvicorn hub.api.main:app --reload
    open http://127.0.0.1:8000/docs

Endpoints:
    GET  /health                    liveness plus the model version being served
    GET  /model                     model card numbers: evaluation, training window
    POST /score                     one customer's summarised features -> score + reasons
    POST /score/batch               up to 10,000 customers in one call
    POST /score/transactions        one customer's raw order lines -> score + reasons
    GET  /customers/{customer_id}   the current scored record for a known customer
    POST /campaign/plan             budget + assumptions -> expected-profit contact list
    GET  /forecast                  next-quarter revenue forecast with intervals

Security defaults (closed unless configured):

* ``HUB_API_KEYS`` (comma-separated) or ``HUB_API_KEY``: every endpoint except ``/health``
  requires a matching ``X-API-Key`` header. With no key set, those endpoints answer 503,
  unless ``HUB_ALLOW_OPEN=1`` is set for a local demo (``make api`` does this).
* ``HUB_RATE_LIMIT``: requests per minute per key (or per client address when open),
  default 120; more answer 429.
* ``HUB_CORS_ORIGINS``: comma-separated browser origins allowed to call the API; none by
  default.

The model bundle is loaded once per process from ``artifacts/models`` (override with
``HUB_ARTIFACTS_DIR``). Models are plain text and JSON; nothing is unpickled.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware

from hub import __version__
from hub.analytics.data import PROJECT_ROOT
from hub.api import schemas
from hub.decision import targeting
from hub.features.online import point_in_time_features
from hub.models.scoring import ARTIFACTS_DIR, ScoringBundle

LOGGER = logging.getLogger("hub.api")
DEFAULT_ASSUMPTIONS = targeting.CampaignAssumptions()


@lru_cache(maxsize=1)
def get_bundle() -> ScoringBundle:
    return ScoringBundle.load(Path(os.environ.get("HUB_ARTIFACTS_DIR", ARTIFACTS_DIR)))


@lru_cache(maxsize=1)
def get_scored() -> pd.DataFrame:
    path = Path(
        os.environ.get("HUB_SCORED_PATH", PROJECT_ROOT / "artifacts" / "scored_customers.parquet")
    )
    return pd.read_parquet(path).set_index("customer_id", drop=False)


@lru_cache(maxsize=1)
def get_forecast() -> pd.DataFrame:
    path = PROJECT_ROOT / "artifacts" / "forecast" / "forecasts.parquet"
    return pd.read_parquet(path)


def model_version() -> str:
    meta = get_bundle().metadata
    return f"{meta.get('package_version', __version__)}+{meta.get('scoring_date', 'unknown')}"


DEFAULT_RATE_LIMIT = 120  # requests per minute per key
_WINDOW_SECONDS = 60.0
_calls: dict[str, deque[float]] = defaultdict(deque)
_calls_lock = threading.Lock()


def configured_keys() -> list[str]:
    raw = ",".join(os.environ.get(name, "") for name in ("HUB_API_KEYS", "HUB_API_KEY"))
    return [key.strip() for key in raw.split(",") if key.strip()]


def open_mode() -> bool:
    return os.environ.get("HUB_ALLOW_OPEN", "").strip().lower() in {"1", "true", "yes"}


def _rate_limit() -> int:
    try:
        return max(1, int(os.environ.get("HUB_RATE_LIMIT", DEFAULT_RATE_LIMIT)))
    except ValueError:
        return DEFAULT_RATE_LIMIT


def _check_rate(identity: str) -> None:
    now = time.monotonic()
    with _calls_lock:
        calls = _calls[identity]
        while calls and now - calls[0] > _WINDOW_SECONDS:
            calls.popleft()
        if len(calls) >= _rate_limit():
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "Rate limit reached; try again in a minute.",
                headers={"Retry-After": "60"},
            )
        calls.append(now)


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    keys = configured_keys()
    if keys:
        if not (x_api_key and any(secrets.compare_digest(x_api_key, key) for key in keys)):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, "Missing or invalid X-API-Key header."
            )
        identity = "key:" + x_api_key[-6:]
    elif open_mode():
        identity = "ip:" + (request.client.host if request.client else "unknown")
    else:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "No API key is configured. Set HUB_API_KEYS, or HUB_ALLOW_OPEN=1 for a local demo.",
        )
    _check_rate(identity)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if not configured_keys():
        LOGGER.warning(
            "No API key is set: scoring endpoints are %s.",
            "open (HUB_ALLOW_OPEN)" if open_mode() else "closed until HUB_API_KEYS is set",
        )
    get_bundle()  # fail at startup, not on the first request, if the bundle is missing
    yield


app = FastAPI(
    lifespan=lifespan,
    title="E-Commerce Intelligence Hub API",
    version=__version__,
    description=(
        "Customer churn risk, 90-day value, segments and plain-English reasons, plus an "
        "expected-profit retention planner. Every probability is from a model evaluated on "
        "held-out time periods; see `/model`."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.environ.get("HUB_CORS_ORIGINS", "").split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
)
Protected = Annotated[None, Depends(require_api_key)]


def _frame_from_features(customers: list[schemas.CustomerFeatures]) -> pd.DataFrame:
    default_date = pd.Timestamp(get_bundle().metadata.get("scoring_date", pd.Timestamp.today()))
    rows = []
    for customer in customers:
        row = customer.model_dump()
        row["snapshot_date"] = (
            pd.Timestamp(row["snapshot_date"]) if row["snapshot_date"] else default_date
        )
        row["avg_days_between_orders"] = (
            np.nan if row["avg_days_between_orders"] is None else row["avg_days_between_orders"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _scores(frame: pd.DataFrame) -> list[schemas.Score]:
    bundle = get_bundle()
    scored = bundle.score(frame)
    explanations = bundle.explain(frame)
    economics = targeting.expected_profit(
        scored["p_churn"].to_numpy(),
        scored["expected_spend_if_active"].to_numpy(),
        DEFAULT_ASSUMPTIONS,
    )
    results = []
    for position, index in enumerate(frame.index):
        row = scored.loc[index]
        explanation = explanations[position]
        drivers = sorted(
            explanation["raises_risk"] + explanation["lowers_risk"],
            key=lambda driver: -abs(driver["contribution"]),
        )[:3]
        break_even = targeting.break_even_save_rate(
            float(row["p_churn"]), float(row["expected_spend_if_active"]), DEFAULT_ASSUMPTIONS
        )
        customer_id = frame.loc[index].get("customer_id")
        results.append(
            schemas.Score(
                customer_id=None if pd.isna(customer_id) else int(customer_id),
                p_churn=float(row["p_churn"]),
                customer_state=str(row["customer_state"]),
                risk_band=row["risk_band"],
                expected_revenue_90d=float(row["expected_revenue_90d"]),
                expected_spend_if_active=float(row["expected_spend_if_active"]),
                clv_bgnbd_90d=float(row["clv_bgnbd_90d"]),
                p_alive=float(row["p_alive"]),
                expected_purchases_90d=float(row["expected_purchases_90d"]),
                segment=str(row["segment"]),
                expected_campaign_profit=float(economics["expected_profit"].iloc[position]),
                break_even_save_rate=None if not np.isfinite(break_even) else break_even,
                drivers=[schemas.Driver(**driver) for driver in drivers],
            )
        )
    return results


@app.get("/health", response_model=schemas.Health, tags=["ops"])
def health() -> schemas.Health:
    return schemas.Health(
        status="ok",
        model_version=model_version(),
        scoring_date=str(get_bundle().metadata.get("scoring_date")),
        customers_scored=len(get_scored()),
    )


@app.get("/model", tags=["ops"])
def model_card(_: Protected) -> dict[str, Any]:
    return {"model_version": model_version(), **get_bundle().metadata}


@app.post("/score", response_model=schemas.Score, tags=["scoring"])
def score(customer: schemas.CustomerFeatures, _: Protected) -> schemas.Score:
    return _scores(_frame_from_features([customer]))[0]


@app.post("/score/batch", response_model=schemas.BatchResponse, tags=["scoring"])
def score_batch(request: schemas.BatchRequest, _: Protected) -> schemas.BatchResponse:
    return schemas.BatchResponse(
        model_version=model_version(), scores=_scores(_frame_from_features(request.customers))
    )


@app.post("/score/transactions", response_model=schemas.Score, tags=["scoring"])
def score_transactions(request: schemas.TransactionsRequest, _: Protected) -> schemas.Score:
    lines = pd.DataFrame([line.model_dump() for line in request.lines])
    lines["invoice_date"] = pd.to_datetime(lines["invoice_date"], utc=True).dt.tz_convert(None)
    refund = lines["is_refund"] | (lines["quantity"] < 0)
    lines = lines.assign(
        customer_id=pd.array([request.customer_id or 0] * len(lines), dtype="Int64"),
        quantity=np.where(refund, -lines["quantity"].abs(), lines["quantity"]),
        revenue=np.where(refund, -lines["revenue"].abs(), lines["revenue"]),
        is_cancellation=refund,
        is_adjustment=False,
        is_product=True,
    )
    as_of = (
        pd.Timestamp(request.as_of).tz_localize(None)
        if request.as_of
        else lines["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    )
    features = point_in_time_features(lines, as_of)
    if features.empty or int(features["frequency"].iloc[0]) == 0:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "No purchase before the as-of date: there is nothing to score yet.",
        )
    features["customer_id"] = request.customer_id
    return _scores(features)[0]


@app.get("/customers/{customer_id}", tags=["customers"])
def customer(customer_id: int, _: Protected) -> dict[str, Any]:
    scored = get_scored()
    if customer_id not in scored.index:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"Customer {customer_id} is not in the scored base."
        )
    record = scored.loc[[customer_id]].reset_index(drop=True)
    explanation = get_bundle().explain(record)[0]
    row = record.iloc[0].to_dict()
    clean = {
        key: (
            value.isoformat()
            if isinstance(value, pd.Timestamp)
            else None
            if pd.isna(value)
            else value
        )
        for key, value in row.items()
    }
    return {**clean, "explanation": explanation}


@app.post("/campaign/plan", response_model=schemas.CampaignResponse, tags=["decisions"])
def campaign_plan(request: schemas.CampaignRequest, _: Protected) -> schemas.CampaignResponse:
    try:
        assumptions = targeting.CampaignAssumptions(
            margin=request.margin,
            discount=request.discount,
            contact_cost=request.contact_cost,
            save_rate=request.save_rate,
            redemption_rate=request.redemption_rate,
        )
    except ValueError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error
    scored = get_scored().reset_index(drop=True)
    plan = targeting.allocate_budget(
        scored["p_churn"].to_numpy(),
        scored["expected_spend_if_active"].to_numpy(),
        assumptions,
        request.budget,
    )
    chosen = plan.loc[plan["selected"]]
    targets = [
        schemas.CampaignTarget(
            customer_id=int(scored.loc[index, "customer_id"]),
            segment=str(scored.loc[index, "segment"]),
            p_churn=float(scored.loc[index, "p_churn"]),
            expected_spend_if_active=float(scored.loc[index, "expected_spend_if_active"]),
            expected_profit=float(chosen.loc[index, "expected_profit"]),
            cash_cost=float(chosen.loc[index, "cash_cost"]),
        )
        for index in chosen.index[: request.limit]
    ]
    cash = float(chosen["cash_cost"].sum())
    profit = float(chosen["expected_profit"].sum())
    return schemas.CampaignResponse(
        assumptions=assumptions.as_dict(),
        contacted=len(chosen),
        cash_cost=cash,
        expected_profit=profit,
        expected_saved_revenue=float(chosen["expected_saved_revenue"].sum()),
        roi=profit / cash if cash > 0 else None,
        targets=targets,
    )


@app.get("/forecast", tags=["forecast"])
def forecast(_: Protected, model: str | None = None) -> dict[str, Any]:
    frame = get_forecast()
    chosen = model or _chosen_forecast_model()
    subset = frame.loc[frame["model"] == chosen]
    if subset.empty:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No forecast for model {chosen!r}.")
    weeks = [
        {**{key: float(value) for key, value in row.items() if key not in ("week", "model")},
         "week": row["week"].date().isoformat()}
        for row in subset.to_dict(orient="records")
    ]  # fmt: skip
    return {"model": chosen, "weeks": weeks, "total_mean": float(subset["mean"].sum())}


def _chosen_forecast_model() -> str:
    path = PROJECT_ROOT / "reports" / "forecast.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["selection"]["chosen"]
    return "seasonal_naive"
