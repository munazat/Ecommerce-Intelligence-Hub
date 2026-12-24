"""Tests for the FastAPI scoring service, run against the committed model bundle."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hub.api import main as api_main
from hub.api.main import app, get_scored

CUSTOMER = {
    "customer_id": 1,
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
}


@pytest.fixture(autouse=True)
def _open_api(monkeypatch):
    """Tests run the API in local-demo mode unless a test sets keys itself."""
    monkeypatch.setenv("HUB_ALLOW_OPEN", "1")
    monkeypatch.delenv("HUB_API_KEY", raising=False)
    monkeypatch.delenv("HUB_API_KEYS", raising=False)
    monkeypatch.setenv("HUB_RATE_LIMIT", "100000")
    api_main._calls.clear()


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_the_served_model(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["customers_scored"] > 1000
    assert "+" in body["model_version"]


def test_score_returns_probabilities_values_and_reasons(client: TestClient) -> None:
    response = client.post("/score", json=CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["p_churn"] <= 1.0
    assert body["risk_band"] in {"low", "medium", "high"}
    assert body["expected_revenue_90d"] >= 0
    assert len(body["drivers"]) == 3
    assert all(driver["sentence"].endswith("churn risk.") for driver in body["drivers"])


def test_a_lapsing_customer_scores_riskier_than_an_active_one(client: TestClient) -> None:
    active = client.post("/score", json={**CUSTOMER, "recency_days": 5}).json()
    lapsing = client.post("/score", json={**CUSTOMER, "recency_days": 300}).json()
    assert lapsing["p_churn"] > active["p_churn"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"recency_days": 700}, "recency_days cannot exceed tenure_days"),
        ({"return_rate": 1.5}, "less than or equal to 1"),
        ({"avg_days_between_orders": None}, "avg_days_between_orders is required"),
        ({"frequency": 0}, "greater than or equal to 1"),
    ],
)
def test_impossible_customers_are_rejected_with_the_reason(
    client: TestClient, change: dict, message: str
) -> None:
    response = client.post("/score", json={**CUSTOMER, **change})
    assert response.status_code == 422
    assert message in response.text


def test_batch_scores_every_customer_in_order(client: TestClient) -> None:
    customers = [{**CUSTOMER, "customer_id": i, "recency_days": 10 * i} for i in range(1, 6)]
    body = client.post("/score/batch", json={"customers": customers}).json()
    assert [score["customer_id"] for score in body["scores"]] == [1, 2, 3, 4, 5]


def test_transactions_endpoint_scores_from_raw_order_lines(client: TestClient) -> None:
    lines = [
        {"invoice_no": f"{i}", "invoice_date": f"2011-{month:02d}-10T10:00:00", "quantity": 12,
         "revenue": 240.0}
        for i, month in enumerate(range(1, 10), start=1)
    ]  # fmt: skip
    lines.append({"invoice_no": "C10", "invoice_date": "2011-09-12T10:00:00", "quantity": 2,
                  "revenue": 40.0, "is_refund": True})  # fmt: skip
    body = client.post(
        "/score/transactions",
        json={"customer_id": 7, "as_of": "2011-12-01T00:00:00", "lines": lines},
    ).json()
    assert body["customer_id"] == 7
    assert 0.0 <= body["p_churn"] <= 1.0


def test_transactions_with_only_refunds_cannot_be_scored(client: TestClient) -> None:
    lines = [{"invoice_no": "C1", "invoice_date": "2011-01-01T00:00:00", "quantity": 1,
              "revenue": 10.0, "is_refund": True}]  # fmt: skip
    assert client.post("/score/transactions", json={"lines": lines}).status_code == 422


def test_known_customer_lookup_and_unknown_customer(client: TestClient) -> None:
    known = int(get_scored()["customer_id"].iloc[0])
    body = client.get(f"/customers/{known}").json()
    assert body["customer_id"] == known
    assert body["explanation"]["summary"]
    assert client.get("/customers/1").status_code == 404


def test_campaign_plan_respects_budget_and_assumptions(client: TestClient) -> None:
    body = client.post("/campaign/plan", json={"budget": 1000, "limit": 10}).json()
    assert body["cash_cost"] <= 1000
    assert len(body["targets"]) <= 10
    assert all(target["expected_profit"] > 0 for target in body["targets"])

    bigger = client.post("/campaign/plan", json={"budget": 4000}).json()
    assert bigger["expected_profit"] >= body["expected_profit"]
    assert client.post("/campaign/plan", json={"discount": 0.5}).status_code == 422


def test_forecast_returns_thirteen_weeks(client: TestClient) -> None:
    body = client.get("/forecast").json()
    assert len(body["weeks"]) == 13
    assert all(week["lo80"] <= week["mean"] <= week["hi80"] for week in body["weeks"])
    assert client.get("/forecast", params={"model": "nope"}).status_code == 404


def test_api_key_is_enforced_when_configured(monkeypatch, client: TestClient) -> None:
    monkeypatch.setenv("HUB_API_KEY", "secret")
    assert client.post("/score", json=CUSTOMER).status_code == 401
    assert client.post("/score", json=CUSTOMER, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_several_keys_are_accepted(monkeypatch, client: TestClient) -> None:
    monkeypatch.setenv("HUB_API_KEYS", "client-a, client-b")
    for key in ("client-a", "client-b"):
        assert client.post("/score", json=CUSTOMER, headers={"X-API-Key": key}).status_code == 200
    assert client.post("/score", json=CUSTOMER, headers={"X-API-Key": "nope"}).status_code == 401


def test_api_is_closed_without_keys_unless_opened(monkeypatch, client: TestClient) -> None:
    monkeypatch.delenv("HUB_ALLOW_OPEN")
    response = client.post("/score", json=CUSTOMER)
    assert response.status_code == 503
    assert "HUB_API_KEYS" in response.json()["detail"]
    assert client.get("/health").status_code == 200


def test_rate_limit_per_key(monkeypatch, client: TestClient) -> None:
    monkeypatch.setenv("HUB_API_KEY", "secret")
    monkeypatch.setenv("HUB_RATE_LIMIT", "3")
    headers = {"X-API-Key": "secret"}
    codes = [client.post("/score", json=CUSTOMER, headers=headers).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_no_cross_origin_access_by_default(client: TestClient) -> None:
    response = client.options(
        "/score",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in response.headers


def test_scored_base_is_unique_per_customer() -> None:
    scored = get_scored()
    assert not scored["customer_id"].duplicated().any()
    assert isinstance(scored.index, pd.Index)
