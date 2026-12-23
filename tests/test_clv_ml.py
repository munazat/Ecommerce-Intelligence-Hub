"""Tests for the churn/CLV models, the explanation layer, the scoring bundle and survival.

Everything runs on a synthetic snapshot panel with a planted signal, so the tests are fast
and need no warehouse. The panel is built so that a model which ignores the features cannot
pass: churn is driven by recency relative to the customer's own buying rhythm, and spend by
past order value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

from hub.evaluation import metrics, splits
from hub.features.engineering import FEATURES, build_features, linear_features
from hub.models import churn_survival, clv_ml, explain
from hub.models import segmentation as seg
from hub.models.clv_probabilistic import fit_probabilistic_clv
from hub.models.scoring import ScoringBundle, SegmentAssigner, risk_band


def synthetic_snapshots(n_customers: int = 260, n_snapshots: int = 14, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n_snapshots):
        date = pd.Timestamp("2010-02-01") + pd.DateOffset(months=index)
        for customer in range(n_customers):
            frequency = int(rng.integers(1, 15))
            tenure = int(rng.integers(60, 600))
            gap = tenure / max(frequency - 1, 1)
            recency = int(min(tenure, rng.exponential(gap)))
            monetary = float(rng.lognormal(5.5, 0.6))
            overdue = recency / max(gap, 1.0)
            churned = bool(
                rng.random() < 1 / (1 + np.exp(-(1.4 * overdue - 1.2 - 0.08 * frequency)))
            )
            future_orders = 0 if churned else int(rng.integers(1, 4))
            rows.append(
                {
                    "snapshot_date": date,
                    "customer_id": customer,
                    "label_horizon_days": 90,
                    "recency_days": recency,
                    "tenure_days": tenure,
                    "frequency": frequency,
                    "invoice_count": frequency + int(rng.integers(0, 2)),
                    "monetary": monetary,
                    "line_count": frequency * int(rng.integers(3, 30)),
                    "distinct_products": int(rng.integers(1, 200)),
                    "active_days": frequency,
                    "units": float(frequency * rng.integers(10, 300)),
                    "net_revenue": monetary * frequency * 0.97,
                    "gross_revenue": monetary * frequency,
                    "return_rate": float(rng.beta(1, 30)),
                    "avg_days_between_orders": gap if frequency > 1 else np.nan,
                    "was_active_in_prior_window": True,
                    "is_label_window_complete": index < n_snapshots - 2,
                    "future_orders": future_orders,
                    "future_revenue": 0.0 if churned else monetary * future_orders,
                    "churned": churned,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return synthetic_snapshots()


@pytest.fixture(scope="module")
def fitted(panel: pd.DataFrame):
    split = splits.temporal_split(panel, n_test_snapshots=2)
    tuning = clv_ml.tune_churn(split.train, n_trials=3, n_folds=3)
    churn = clv_ml.fit_churn_model(split.train, tuning)
    spend = clv_ml.fit_spend_model(split.train)
    return split, tuning, churn, spend


def test_build_features_is_row_local_and_ordered(panel: pd.DataFrame) -> None:
    full = build_features(panel)
    alone = build_features(panel.iloc[[5]])

    assert list(full.columns) == list(FEATURES)
    # A row's features must not depend on which other rows were passed alongside it.
    pd.testing.assert_series_equal(full.iloc[5], alone.iloc[0], check_names=False)


def test_overdue_ratio_and_single_purchase_flag() -> None:
    frame = synthetic_snapshots(n_customers=3, n_snapshots=1).assign(
        recency_days=[30, 30, 200],
        tenure_days=[300, 300, 200],
        frequency=[11, 1, 1],
        avg_days_between_orders=[30.0, np.nan, np.nan],
    )
    features = build_features(frame)

    assert features["overdue_ratio"].tolist() == pytest.approx([1.0, 0.1, 1.0])
    assert features["is_single_purchase"].tolist() == [0.0, 1.0, 1.0]


def test_linear_features_have_no_nulls(panel: pd.DataFrame) -> None:
    assert not linear_features(panel).isna().any().any()


def test_build_features_names_missing_columns() -> None:
    with pytest.raises(KeyError, match="recency_days"):
        build_features(pd.DataFrame({"frequency": [1]}))


def test_churn_model_learns_the_planted_signal(fitted) -> None:
    split, _, churn, _ = fitted
    y = split.test["churned"].to_numpy(dtype=float)
    probability = churn.predict_proba(split.test)

    assert ((probability >= 0) & (probability <= 1)).all()
    assert metrics.roc_auc(y, probability) > 0.7
    assert metrics.lift_at_fraction(y, probability) > 1.3


def test_tuning_only_ever_validates_inside_the_training_window(fitted) -> None:
    split, tuning, _, _ = fitted
    covered = split.train.reset_index(drop=True).loc[tuning.oof_index, "snapshot_date"]

    assert covered.max() < split.boundary
    assert tuning.rounds > 0


def test_contributions_add_up_to_the_raw_log_odds(fitted) -> None:
    split, _, churn, _ = fitted
    rows = split.test.head(20)
    contributions = churn.contributions(rows)
    raw = churn.raw_score(rows)

    log_odds = contributions.sum(axis=1).to_numpy()
    assert 1 / (1 + np.exp(-log_odds)) == pytest.approx(raw, abs=1e-6)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrators_are_monotone_and_round_trip(fitted, method: str) -> None:
    _, tuning, _, _ = fitted
    split = fitted[0]
    y = split.train.reset_index(drop=True).loc[tuning.oof_index, "churned"].to_numpy(dtype=float)
    calibrator = clv_ml.Calibrator.fit(tuning.oof_raw, y, method)
    grid = np.linspace(0.01, 0.99, 50)

    transformed = calibrator.transform(grid)
    assert (np.diff(transformed) >= -1e-12).all()
    restored = clv_ml.Calibrator.from_dict(calibrator.as_dict())
    assert restored.transform(grid) == pytest.approx(transformed)


def test_spend_model_is_positive_and_tracks_order_value(fitted) -> None:
    split, _, _, spend = fitted
    buyers = clv_ml.buyers(split.test)
    predicted = spend.predict(buyers)

    assert (predicted > 0).all()
    assert metrics.regression_metrics(buyers["future_revenue"], predicted)["spearman"] > 0.3


def test_expected_revenue_is_the_hurdle_product(fitted) -> None:
    split, _, churn, spend = fitted
    rows = split.test.head(10)

    expected = clv_ml.expected_revenue(churn, spend, rows)
    assert expected == pytest.approx((1 - churn.predict_proba(rows)) * spend.predict(rows))


def test_baselines_produce_one_score_per_row(panel: pd.DataFrame) -> None:
    train = panel.loc[panel["is_label_window_complete"]]
    logistic = clv_ml.fit_logistic(train)

    assert logistic.predict_proba(linear_features(panel))[:, 1].shape == (len(panel),)
    assert clv_ml.recency_rule(panel).tolist() == panel["recency_days"].astype(float).tolist()
    assert (clv_ml.run_rate_revenue(panel) >= 0).all()


def test_explanations_are_signed_ordered_and_worded(fitted) -> None:
    split, _, churn, _ = fitted
    rows = split.test.head(1)
    contributions = churn.contributions(rows).iloc[0]
    features = build_features(rows).iloc[0]

    explanation = explain.explain_customer(contributions, features, n=3)

    assert all(driver["contribution"] > 0 for driver in explanation["raises_risk"])
    assert all(driver["contribution"] < 0 for driver in explanation["lowers_risk"])
    assert len(explanation["summary"]) == 3
    assert all(sentence.endswith("churn risk.") for sentence in explanation["summary"])


def test_format_value_uses_business_units() -> None:
    assert explain.format_value("gross_revenue", 1234.5) == "£1,234"
    assert explain.format_value("recency_days", 45) == "45 days"
    assert explain.format_value("return_rate", 0.125) == "12.5%"
    assert explain.format_value("snapshot_month", 12) == "December"
    assert explain.format_value("avg_days_between_orders", float("nan")) == "not yet observed"


def test_model_files_round_trip(tmp_path, fitted) -> None:
    split, _, churn, spend = fitted
    churn.save(tmp_path)
    spend.save(tmp_path)

    loaded_churn = clv_ml.ChurnModel.load(tmp_path)
    loaded_spend = clv_ml.SpendModel.load(tmp_path)
    assert loaded_churn.predict_proba(split.test) == pytest.approx(churn.predict_proba(split.test))
    assert loaded_spend.predict(split.test) == pytest.approx(spend.predict(split.test))


def test_segment_assigner_reproduces_kmeans_labels(panel: pd.DataFrame) -> None:
    frame = seg.build_segment_frame(panel, panel["snapshot_date"].iloc[0])
    prepared = seg.prepare_matrix(frame)
    labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(prepared.scaled)
    names = {0: "a", 1: "b", 2: "c"}

    assigner = SegmentAssigner.fit(frame, labels, names)
    restored = SegmentAssigner.from_dict(assigner.as_dict())

    assert (restored.assign(frame) == np.array([names[label] for label in labels])).all()


def test_scoring_bundle_round_trips_and_scores(tmp_path, panel: pd.DataFrame, fitted) -> None:
    split, _, churn, spend = fitted
    first = panel.loc[panel["snapshot_date"] == panel["snapshot_date"].min()]
    frame = seg.build_segment_frame(panel, first["snapshot_date"].iloc[0])
    labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(
        seg.prepare_matrix(frame).scaled
    )
    bundle = ScoringBundle(
        churn=churn,
        spend=spend,
        probabilistic=fit_probabilistic_clv(first),
        segments=SegmentAssigner.fit(frame, labels, {0: "x", 1: "y"}),
        metadata={"scoring_date": "2011-01-01"},
    )
    bundle.save(tmp_path)
    loaded = ScoringBundle.load(tmp_path)

    scored = loaded.score(split.test.head(25))
    assert {"p_churn", "expected_revenue_90d", "clv_bgnbd_90d", "segment", "risk_band"} <= set(
        scored.columns
    )
    assert scored["p_churn"].to_numpy() == pytest.approx(
        bundle.score(split.test.head(25))["p_churn"]
    )
    assert len(loaded.explain(split.test.head(2))) == 2


def test_scoring_bundle_load_explains_how_to_build_it(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="hub.models.train"):
        ScoringBundle.load(tmp_path)


def test_risk_bands_cover_the_unit_interval() -> None:
    assert risk_band(np.array([0.0, 0.29, 0.3, 0.59, 0.6, 1.0])).tolist() == [
        "low",
        "low",
        "medium",
        "medium",
        "high",
        "high",
    ]


def _orders(rows: list[tuple[int, str, bool]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": pd.array([row[0] for row in rows], dtype="Int64"),
            "invoice_date": pd.to_datetime([row[1] for row in rows]),
            "is_cancellation": [row[2] for row in rows],
            "is_adjustment": False,
            "gross_revenue": 100.0,
            "line_count": 5,
            "country": "United Kingdom",
        }
    )


def test_lifetimes_dates_lapses_and_censors_recent_customers() -> None:
    orders = _orders(
        [
            # Customer 1: buys monthly, then a 150-day gap -> lapse dated at 2010-03-01.
            (1, "2010-01-01", False),
            (1, "2010-02-01", False),
            (1, "2010-03-01", False),
            (1, "2010-07-29", False),
            # Customer 2: one order long before the end of data -> lapses immediately.
            (2, "2010-01-15", False),
            # Customer 3: last order inside the final 90 days -> censored.
            (3, "2010-06-01", False),
            (3, "2010-11-20", True),  # a refund is not activity
            (3, "2010-11-25", False),
            (4, "2010-12-31", False),
        ]
    )
    frame = churn_survival.lifetimes(orders).set_index("customer_id")

    assert frame.loc[1, "event"]
    assert frame.loc[1, "duration_days"] == pytest.approx(59.0)
    assert frame.loc[2, "event"]
    assert frame.loc[2, "duration_days"] == pytest.approx(0.5)
    # Customer 3 had a 177-day gap before the final order, so that earlier lapse counts.
    assert frame.loc[3, "event"]
    assert not frame.loc[4, "event"]
