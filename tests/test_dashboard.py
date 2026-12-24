"""Every dashboard page renders from committed artifacts without raising.

Streamlit's AppTest runs each page script headlessly, so a broken column name, a missing
artifact or a renamed report key fails CI instead of failing in front of a client.
"""

from __future__ import annotations

import importlib
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from hub.analytics.data import PROJECT_ROOT
from hub.dashboard import artifacts as dash

APP_DIR = PROJECT_ROOT / "app"
VIEWS = sorted(p.name for p in (APP_DIR / "views").glob("*.py"))


@pytest.fixture(autouse=True)
def _app_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(APP_DIR))
    yield
    for name in [m for m in sys.modules if m.startswith("hubui")]:
        del sys.modules[name]


@pytest.mark.parametrize("view", VIEWS)
def test_page_renders_without_exceptions(view):
    app = AppTest.from_file(str(APP_DIR / "views" / view), default_timeout=120)
    app.run()
    assert not app.exception, [e.message for e in app.exception]


def test_upload_page_scores_the_sample():
    app = AppTest.from_file(str(APP_DIR / "views" / "upload.py"), default_timeout=180)
    app.run()
    app.selectbox[0].select("Sample Shopify export (195 customers)").run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error
    # Nothing is shown until the owner confirms the file was read as their shop.
    assert any("Does this match your shop?" in h.value for h in app.subheader)
    assert not any("What it means" in h.value for h in app.subheader)
    app.checkbox(key="confirmed").check().run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error
    assert any("What it means" in h.value for h in app.subheader)
    assert any("Discount Leak Check" in h.value for h in app.subheader)
    assert any("hold out" in c.value for c in app.caption)


def test_result_page_reads_the_simulated_example():
    app = AppTest.from_file(str(APP_DIR / "views" / "result.py"), default_timeout=180)
    app.run()
    assert any("Upload both files" in i.value for i in app.info)
    app.toggle[0].set_value(True).run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error
    assert any(h.value in {"The campaign made money", "Not clear yet", "The campaign lost money"}
               for h in app.subheader)  # fmt: skip
    assert any("Simulated data" in i.value for i in app.info)


def test_upload_page_stops_when_too_many_rows_are_unreadable(tmp_path, monkeypatch):
    data = importlib.import_module("hubui.data")  # importable once the fixture adds app/
    frame = pd.read_csv(data.SAMPLE_DIR / "shopify_orders_sample.csv", dtype=str)
    frame.loc[frame.index % 5 == 0, "Created at"] = "not a date"
    sample = tmp_path / "shopify_orders_sample.csv"
    frame.to_csv(sample, index=False)
    (tmp_path / "online_retail_ii_sample.csv").write_bytes(b"")
    monkeypatch.setattr(data, "SAMPLE_DIR", tmp_path)
    app = AppTest.from_file(str(APP_DIR / "views" / "upload.py"), default_timeout=180)
    app.run()
    app.selectbox[0].select("Sample Shopify export (195 customers)").run()
    assert not app.exception, [e.message for e in app.exception]
    assert any("could not be used" in e.value for e in app.error)


def test_campaign_budget_changes_the_list():
    app = AppTest.from_file(str(APP_DIR / "views" / "campaign.py"), default_timeout=120)
    app.run()

    def contacts_card() -> str:
        return next(m.value for m in app.markdown if "Customers to contact" in m.value)

    default_budget = contacts_card()
    app.number_input[0].set_value(500).run()
    assert not app.exception
    assert contacts_card() != default_budget


def test_monthly_aggregate_keeps_all_row_separate():
    orders = pd.DataFrame(
        {
            "invoice_no": ["1", "2", "3", "C4"],
            "invoice_date": pd.to_datetime(
                ["2011-01-05", "2011-01-20", "2011-02-02", "2011-02-03"]
            ),
            "customer_id": pd.array([10, 10, 11, 10], dtype="Int64"),
            "country": ["UK", "France", "UK", "UK"],
            "is_cancellation": [False, False, False, True],
            "is_adjustment": [False] * 4,
            "net_revenue": [100.0, 50.0, 30.0, -20.0],
            "gross_revenue": [100.0, 50.0, 30.0, 0.0],
        }
    )
    out = dash.monthly_by_country(orders).set_index(["country", "month"])
    jan = out.loc[("All", pd.Timestamp("2011-01-01"))]
    assert jan["customers"] == 1  # one customer in two countries is still one customer
    assert jan["new_customers"] == 1
    feb = out.loc[("All", pd.Timestamp("2011-02-01"))]
    assert feb["net_revenue"] == pytest.approx(10.0)
    assert feb["orders"] == 1  # the cancellation is not an order
    assert out.loc[("UK", pd.Timestamp("2011-02-01")), "new_customers"] == 1


def test_committed_cohort_table_has_no_unobservable_cells():
    cohorts = pd.read_parquet(dash.DASHBOARD_DIR / "cohorts.parquet")
    assert cohorts["value"].notna().all()
    sizes = cohorts.loc[cohorts["metric"] == "cohort_size"]
    assert set(sizes["market"]) == {"All", "United Kingdom", "International"}
