"""Tests for the executive-brief engine: insight templates, PDF rendering and the client path."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from hub.analytics.data import PROJECT_ROOT
from hub.exports import to_safe_csv
from hub.reporting import insights as ins
from hub.reporting.build import build_client_report
from hub.reporting.pdf import Kpi, ReportContext, build_pdf

SAMPLE = PROJECT_ROOT / "data" / "sample" / "shopify_orders_sample.csv"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(2_130_000, "£2.13m"), (51_000, "£51k"), (8_973, "£8,973"), (-21_000, "-£21k")],
)
def test_gbp_formats_by_magnitude(value, expected):
    assert ins.gbp(value) == expected


def test_pct_respects_digits():
    assert ins.pct(0.3814) == "38.1%"
    assert ins.pct(0.3814, 0) == "38%"


def test_trend_insight_reports_direction_and_needs_a_year_of_history():
    weeks = pd.Series(np.r_[np.full(52, 100.0), np.full(13, 90.0)])
    [insight] = ins.trend_insights(weeks)
    assert "down 10.0%" in insight.text
    assert "-10.0% year on year" in insight.text
    assert ins.trend_insights(weeks.iloc[:60]) == []


def test_reference_insights_skip_missing_sources(tmp_path):
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "production": {
                    "risk_bands": {"high": 10},
                    "scored_customers": 40,
                    "revenue_at_risk_90d": 12_345.0,
                }
            }
        ),
        encoding="utf-8",
    )
    texts = [i.text for i in ins.reference_insights(tmp_path) if i.source.startswith("reports")]
    assert texts == [
        "10 of 40 customers are high churn risk; £12k of 90-day revenue is at stake if they lapse."
    ]
    assert ins.reference_actions(tmp_path) == []


def test_build_pdf_writes_a_valid_document(tmp_path):
    context = ReportContext(
        title="Test brief",
        subtitle="Synthetic",
        data_as_of="2024-01-01",
        version="test",
        kpis=[Kpi("Revenue", "£1m", "note"), Kpi("Customers", "10")],
        insights=["One finding."],
        actions=["Do one thing."],
        table=pd.DataFrame({"Segment": ["A"], "Customers": ["10"]}),
        table_title="Segments",
        images=[],
        methodology="Method.",
        assumptions={"margin": "40%"},
    )
    path = build_pdf(context, tmp_path / "brief.pdf")
    data = path.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) > 1_000


def test_client_brief_end_to_end_from_sample_export(tmp_path):
    path, analysis = build_client_report(SAMPLE, "Sample store", tmp_path / "client.pdf")
    assert path.read_bytes().startswith(b"%PDF")
    assert len(analysis.customers) > 100
    assert analysis.customers["contact"].any()


def test_store_names_with_markup_do_not_break_the_pdf(tmp_path):
    path, _ = build_client_report(
        SAMPLE, "Tom & Jerry's <b>Shop</b> <unclosed", tmp_path / "client.pdf"
    )
    assert path.read_bytes().startswith(b"%PDF")


def test_money_puts_the_sign_first_and_uses_the_store_currency():
    assert ins.money(-1302, "GBP") == "-£1,302"
    assert ins.money(2_500_000, "PKR") == "Rs 2.50m"
    assert ins.money(14_200, "USD") == "$14k"
    assert ins.money(50, "SEK") == "SEK 50"


def test_contact_list_csv_neutralises_formulas():
    frame = pd.DataFrame(
        {
            "customer_key": ['=HYPERLINK("http://evil.example")', "+44 7700", "@sum", "ok@x.com"],
            "expected_profit": [-4.5, 1.0, 2.0, 3.0],
        }
    )
    text = to_safe_csv(frame).decode("utf-8-sig")
    assert "'=HYPERLINK" in text
    assert "'+44 7700" in text
    assert "'@sum" in text
    assert "ok@x.com" in text and "'ok@x.com" not in text
    assert "-4.5" in text and "'-4.5" not in text
