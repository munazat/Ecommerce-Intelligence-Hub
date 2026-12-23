"""Tests for the Phase 5 evaluation harness.

These are pure functions over small hand-built frames, so they run without the warehouse and
every expected value below can be checked with a calculator. The point of the file is to pin
the semantics that a wrong-but-plausible metric would silently violate: that a temporal split
never shares a snapshot between train and test, that censored rows cannot enter training, and
that lift and gains are measured against the base rate rather than against nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hub.evaluation import metrics, splits

FIRST_SNAPSHOT = pd.Timestamp("2011-01-01")


def snapshot_panel(
    *,
    n_snapshots: int = 6,
    n_customers: int = 20,
    n_complete: int = 5,
) -> pd.DataFrame:
    """A synthetic snapshot panel with a genuine recency -> churn relationship.

    Churn is generated from ``recency_days`` so ranking metrics have real signal to find
    rather than scoring noise, and snapshots from ``n_complete`` onward are right-censored so
    the completeness filter has something to exclude. Without both of those a test could pass
    against a harness that does nothing.
    """
    rng = np.random.default_rng(0)
    rows = []
    for index in range(n_snapshots):
        date = FIRST_SNAPSHOT + pd.DateOffset(months=index)
        for customer in range(n_customers):
            recency = int(rng.integers(1, 200))
            churned = bool(rng.random() < recency / 200.0)
            rows.append(
                {
                    "snapshot_date": date,
                    "customer_id": 1000 + customer,
                    "recency_days": recency,
                    "tenure_days": recency + 400,
                    "frequency": int(rng.integers(1, 12)),
                    "future_orders": 0 if churned else int(rng.integers(1, 4)),
                    "future_revenue": 0.0 if churned else float(rng.integers(50, 900)),
                    "is_active": not churned,
                    "churned": churned,
                    "was_active_in_prior_window": True,
                    "is_label_window_complete": index < n_complete,
                }
            )
    return pd.DataFrame(rows)


def test_temporal_split_never_shares_a_snapshot_between_train_and_test() -> None:
    panel = snapshot_panel(n_snapshots=6, n_complete=5)

    result = splits.temporal_split(panel, n_test_snapshots=2)

    assert len(result.train_snapshots) == 3
    assert len(result.test_snapshots) == 2
    assert result.boundary == result.test_snapshots[0]
    assert max(result.train_snapshots) < min(result.test_snapshots)
    assert not set(result.train["snapshot_date"]) & set(result.test["snapshot_date"])


def test_temporal_split_purges_training_rows_whose_labels_overlap_the_test_window() -> None:
    panel = snapshot_panel(n_snapshots=8, n_complete=8).assign(label_horizon_days=90)

    purged = splits.temporal_split(panel, n_test_snapshots=2)
    unpurged = splits.temporal_split(panel, n_test_snapshots=2, purge=False)

    # Boundary is the 7th monthly snapshot (2011-07-01). A training row at 2011-05-01 is
    # labelled through 2011-07-30, so it and 2011-06-01 must go; 2011-04-01 closes 2011-06-30.
    assert purged.boundary == pd.Timestamp("2011-07-01")
    assert max(purged.train_snapshots) == pd.Timestamp("2011-04-01")
    assert max(unpurged.train_snapshots) == pd.Timestamp("2011-06-01")
    assert (splits.label_window_end(purged.train) <= purged.boundary).all()


def test_expanding_folds_validate_forward_and_purge_overlapping_labels() -> None:
    panel = snapshot_panel(n_snapshots=8, n_complete=8).assign(label_horizon_days=90)

    folds = splits.expanding_folds(panel, n_folds=3)

    assert len(folds) == 3
    for train_index, validation_index in folds:
        train_dates = pd.to_datetime(panel.loc[train_index, "snapshot_date"])
        validation_date = pd.to_datetime(panel.loc[validation_index, "snapshot_date"]).unique()
        assert len(validation_date) == 1
        assert (train_dates + pd.Timedelta(days=90) <= validation_date[0]).all()


def test_temporal_split_excludes_right_censored_snapshots_entirely() -> None:
    panel = snapshot_panel(n_snapshots=6, n_complete=5)
    censored = panel.loc[~panel["is_label_window_complete"], "snapshot_date"].unique()
    assert len(censored) == 1, "fixture must produce one censored snapshot"

    result = splits.temporal_split(panel, n_test_snapshots=2)
    combined = pd.concat([result.train, result.test])

    assert combined["is_label_window_complete"].all()
    assert not set(combined["snapshot_date"]) & set(pd.to_datetime(censored))


def test_temporal_split_boundary_follows_the_data_not_a_hardcoded_date() -> None:
    early = snapshot_panel(n_snapshots=6, n_complete=5)
    shifted = snapshot_panel(n_snapshots=6, n_complete=5)
    shifted["snapshot_date"] = shifted["snapshot_date"] + pd.DateOffset(years=3)

    assert (
        splits.temporal_split(early, n_test_snapshots=2).boundary
        != splits.temporal_split(shifted, n_test_snapshots=2).boundary
    )
    assert splits.temporal_split(shifted, n_test_snapshots=2).boundary == (
        FIRST_SNAPSHOT + pd.DateOffset(years=3, months=3)
    )


def test_temporal_split_refuses_to_leave_nothing_to_train_on() -> None:
    panel = snapshot_panel(n_snapshots=3, n_complete=3)

    with pytest.raises(ValueError, match="nothing left to train on"):
        splits.temporal_split(panel, n_test_snapshots=3)


def test_temporal_split_reports_the_base_rate_shift_it_is_measured_under() -> None:
    result = splits.temporal_split(snapshot_panel(), n_test_snapshots=2)

    assert result.train_base_rate == pytest.approx(result.train["churned"].mean())
    assert result.test_base_rate == pytest.approx(result.test["churned"].mean())
    assert result.base_rate_shift == pytest.approx(
        (result.test_base_rate - result.train_base_rate) * 100.0
    )


def test_modelling_frame_drops_inactive_and_refund_only_rows() -> None:
    panel = snapshot_panel(n_snapshots=2, n_customers=10, n_complete=2)
    panel.loc[panel.index[0], "was_active_in_prior_window"] = False
    panel.loc[panel.index[1], "frequency"] = 0

    frame = splits.modelling_frame(panel)

    assert len(frame) == len(panel) - 2
    assert frame["was_active_in_prior_window"].all()
    assert (frame["frequency"] > 0).all()


def test_modelling_frame_keeps_censored_rows_when_scoring() -> None:
    panel = snapshot_panel(n_snapshots=6, n_complete=5)

    training = splits.modelling_frame(panel)
    scoring = splits.modelling_frame(panel, require_complete_window=False)

    assert training["is_label_window_complete"].all()
    assert not scoring["is_label_window_complete"].all()
    assert len(scoring) > len(training)


def test_modelling_frame_normalises_snapshot_date_to_a_comparable_dtype() -> None:
    panel = snapshot_panel(n_snapshots=2, n_complete=2)
    panel["snapshot_date"] = panel["snapshot_date"].dt.date

    frame = splits.modelling_frame(panel)

    assert pd.api.types.is_datetime64_any_dtype(frame["snapshot_date"])
    assert (frame["snapshot_date"] < pd.Timestamp("2020-01-01")).all()


def test_complete_snapshot_dates_rejects_a_panel_with_no_usable_labels() -> None:
    panel = snapshot_panel(n_snapshots=3, n_complete=0)

    with pytest.raises(ValueError, match="complete label window"):
        splits.complete_snapshot_dates(panel)


def test_base_rate_by_snapshot_reports_every_snapshot_separately() -> None:
    frame = splits.modelling_frame(snapshot_panel(n_snapshots=4, n_complete=4))

    table = splits.base_rate_by_snapshot(frame)

    assert len(table) == 4
    assert list(table.columns) == ["snapshot_date", "customers", "churn_rate"]
    assert table["snapshot_date"].is_monotonic_increasing
    assert table["churn_rate"].between(0.0, 1.0).all()
    assert table["customers"].sum() == len(frame)


def test_lift_is_measured_against_the_base_rate() -> None:
    # The highest scores sit on the last 20 rows, so those are the ones a perfect ranker puts
    # at the top of the list.
    y_true = np.zeros(100)
    y_true[80:] = 1.0
    perfect = np.arange(100, dtype=float)

    # Top decile of a perfect ranking is all positives: 1.0 / 0.2 base rate = 5x.
    assert metrics.lift_at_fraction(y_true, perfect) == pytest.approx(5.0)
    # Reversed, the top decile holds no positives at all.
    assert metrics.lift_at_fraction(y_true, -perfect) == pytest.approx(0.0)
    assert metrics.lift_at_fraction(y_true, perfect, fraction=0.2) == pytest.approx(5.0)


def test_lift_is_nan_when_there_is_no_positive_class_to_find() -> None:
    assert np.isnan(metrics.lift_at_fraction(np.zeros(50), np.arange(50, dtype=float)))


def test_cumulative_gains_captures_positives_in_rank_order() -> None:
    y_true = np.zeros(100)
    y_true[80:] = 1.0
    score = np.arange(100, dtype=float)

    gains = metrics.cumulative_gains(y_true, score, fractions=(0.1, 0.2, 0.5))

    assert list(gains["customers"]) == [10, 20, 50]
    assert list(gains["positives_captured"]) == [10, 20, 20]
    assert list(gains["capture_rate"]) == pytest.approx([0.5, 1.0, 1.0])
    assert gains.loc[0, "lift"] == pytest.approx(5.0)


def test_captured_revenue_share_follows_the_ranking() -> None:
    revenue = np.zeros(100)
    revenue[:10] = 100.0
    aligned = np.arange(100, dtype=float)

    assert metrics.captured_revenue_share(revenue, -aligned, fraction=0.1) == pytest.approx(1.0)
    assert metrics.captured_revenue_share(revenue, aligned, fraction=0.1) == pytest.approx(0.0)


def test_calibration_table_bins_on_quantiles_and_reports_the_gap() -> None:
    # Three equal-sized groups whose realised rates exactly match their predicted scores, so
    # a correct implementation must return gaps of about zero in every bin.
    prob = np.repeat([0.1, 0.5, 0.9], 30)
    never_churn = np.zeros(30)
    half_churn = np.repeat([0.0, 1.0], 15)
    ninety_pct_churn = np.repeat([0.0, 1.0], [3, 27])
    y_true = np.concatenate([never_churn, half_churn, ninety_pct_churn])

    table = metrics.calibration_table(y_true, prob, n_bins=3)

    assert list(table["customers"]) == [30, 30, 30]
    assert list(table["mean_predicted"]) == pytest.approx([0.1, 0.5, 0.9])
    assert list(table["realised_rate"]) == pytest.approx([0.0, 0.5, 0.9])
    assert list(table["gap"]) == pytest.approx([-0.1, 0.0, 0.0], abs=1e-9)


def test_calibration_table_refuses_scores_too_concentrated_to_bin() -> None:
    # A model that predicts the base rate for everyone collapses to a single quantile edge,
    # so there is no curve to draw. This is the constant-score baseline used in the paired
    # bootstrap test, so it is a realistic input rather than a contrived one.
    y_true = np.repeat([0.0, 1.0], 25)
    constant = np.full(50, 0.5)

    with pytest.raises(ValueError, match="too concentrated"):
        metrics.calibration_table(y_true, constant, n_bins=5)


def test_rank_metrics_are_nan_rather_than_raising_on_a_single_class() -> None:
    y_true = np.zeros(40)
    score = np.arange(40, dtype=float)

    assert np.isnan(metrics.pr_auc(y_true, score))
    assert np.isnan(metrics.roc_auc(y_true, score))

    mixed_true = np.concatenate([y_true, np.ones(10)])
    mixed_score = np.concatenate([score, np.arange(40, 50, dtype=float)])
    assert 0.0 < metrics.pr_auc(mixed_true, mixed_score) <= 1.0
    assert 0.0 < metrics.roc_auc(mixed_true, mixed_score) <= 1.0


def test_brier_rewards_a_confident_correct_forecast() -> None:
    y_true = np.array([1.0, 1.0, 0.0, 0.0])
    confident = np.array([0.99, 0.99, 0.01, 0.01])
    hedged = np.array([0.6, 0.6, 0.4, 0.4])

    assert metrics.brier(y_true, confident) < metrics.brier(y_true, hedged)
    assert metrics.brier(y_true, confident) == pytest.approx(1e-4)


def test_regression_metrics_are_exact_on_a_hand_computable_case() -> None:
    result = metrics.regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])

    assert result["mae"] == pytest.approx(1.0 / 3.0)
    assert result["rmse"] == pytest.approx(np.sqrt(1.0 / 3.0))
    assert result["bias"] == pytest.approx(1.0 / 3.0)
    assert result["spearman"] == pytest.approx(1.0)
    assert result["mean_actual"] == pytest.approx(2.0)
    assert result["mean_predicted"] == pytest.approx(7.0 / 3.0)


def test_spearman_is_nan_when_a_prediction_is_constant() -> None:
    result = metrics.regression_metrics([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])

    assert np.isnan(result["spearman"])
    # |5-1| + |5-2| + |5-3| = 9, over three rows.
    assert result["mae"] == pytest.approx(3.0)


def test_paired_bootstrap_separates_a_real_model_from_a_constant_one() -> None:
    rng = np.random.default_rng(7)
    y_true = (rng.random(400) < 0.3).astype(float)
    good = y_true + rng.normal(0.0, 0.05, 400)
    constant = np.full(400, 0.3)

    comparison = metrics.paired_bootstrap_ci(
        y_true,
        good,
        constant,
        statistic=metrics.pr_auc,
        metric="pr_auc",
        model_a="signal",
        model_b="base_rate",
        n_bootstrap=200,
    )

    assert comparison.difference > 0.0
    assert comparison.excludes_zero
    assert comparison.ci_low > 0.0
    assert comparison.share_a_better > 0.95
    assert comparison.n_resampled <= 200


def test_paired_bootstrap_does_not_claim_a_difference_between_identical_models() -> None:
    rng = np.random.default_rng(11)
    y_true = (rng.random(300) < 0.4).astype(float)
    score = rng.random(300)

    comparison = metrics.paired_bootstrap_ci(
        y_true,
        score,
        score,
        statistic=metrics.pr_auc,
        metric="pr_auc",
        n_bootstrap=200,
    )

    assert comparison.difference == pytest.approx(0.0)
    assert not comparison.excludes_zero


def test_paired_bootstrap_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        metrics.paired_bootstrap_ci(
            np.zeros(10),
            np.zeros(10),
            np.zeros(9),
            statistic=metrics.pr_auc,
            metric="pr_auc",
        )


def test_metrics_reject_a_non_binary_target() -> None:
    with pytest.raises(ValueError, match="binary"):
        metrics.pr_auc([0, 1, 2, 3], [0.1, 0.2, 0.3, 0.4])
