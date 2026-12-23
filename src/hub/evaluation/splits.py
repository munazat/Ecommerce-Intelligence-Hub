"""Temporal splits and population filters for models trained on ``customer_snapshots``.

The snapshot grain -- one row per (customer_id, snapshot_date) -- is what makes a temporal
split possible at all. Rows are already frozen at a point in time, so splitting on
``snapshot_date`` separates "what we knew then" from "what happened next" without touching a
single feature.

Random K-fold over these rows is an automatic fail: the same customer appears at many
snapshots, so a random split puts near-duplicate rows on both sides and evaluates the model
on history it has effectively already seen. Only a split on time answers the production
question, which is always "trained on the past, scored on the future".

Two filters decide who a model may learn from. Both live here rather than in each caller so
they cannot be applied inconsistently across models that are later compared head-to-head:

* ``is_label_window_complete`` -- snapshots whose 90-day window runs past the end of the data
  carry right-censored labels. A customer who merely ran out of observed history would be
  recorded as churned, so those rows stay out of training but remain usable for scoring.
* ``was_active_in_prior_window`` -- churn means "no purchase in the next 90 days *for a
  customer who was active before it*". Without this filter a customer who lapsed two years
  ago is scored as a fresh churn risk, which inflates the positive class with rows no
  campaign could ever have acted on.

One more rule decides which *training snapshots* are admissible: the purge. A training row at
snapshot ``s`` carries a label measured over ``[s, s + 90 days)``. If that window runs past the
test boundary, the model has been fitted on outcomes that were not yet observable on the day it
claims to be predicting from -- in production, on 2011-06-01 the most recent fully labelled
snapshot is 2011-03-01, not 2011-05-01. Without the purge the model quietly borrows the first
two months of the test period's demand shock. The gap is the same idea as the embargo in
purged cross-validation for financial time series.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

# Twenty snapshots have a complete 90-day label window (2010-02 through 2011-09), so holding
# out the last four gives a 16/4 split by time. Four months rather than one matters: snapshot
# churn rate swings from 31.3% to 57.9%, and a single-month test set could land on an
# unrepresentative quarter and settle the model comparison all by itself.
TEST_SNAPSHOTS = 4


@dataclass(frozen=True)
class TemporalSplit:
    """Train and test rows, plus the diagnostics that make the split itself checkable."""

    train: pd.DataFrame
    test: pd.DataFrame
    boundary: pd.Timestamp
    train_snapshots: tuple[pd.Timestamp, ...]
    test_snapshots: tuple[pd.Timestamp, ...]

    @property
    def train_base_rate(self) -> float:
        """Churn rate in the training window."""
        return float(self.train["churned"].mean())

    @property
    def test_base_rate(self) -> float:
        """Churn rate in the held-out window.

        Reported next to every test metric, because a model that looks strong on a quarter
        where 58% of customers churn is not comparable to one scored on a quarter where 31%
        do. The base rate is the context that stops a headline number being read alone.
        """
        return float(self.test["churned"].mean())

    @property
    def base_rate_shift(self) -> float:
        """Test churn rate minus train churn rate, in percentage points."""
        return (self.test_base_rate - self.train_base_rate) * 100.0


def complete_snapshot_dates(snapshots: pd.DataFrame) -> pd.DatetimeIndex:
    """Snapshot dates whose 90-day label window is fully observed, oldest first."""
    complete = snapshots.loc[snapshots["is_label_window_complete"], "snapshot_date"]
    dates = pd.DatetimeIndex(pd.to_datetime(complete).drop_duplicates().sort_values())
    if len(dates) == 0:
        raise ValueError("No snapshot has a complete label window.")
    return dates


def modelling_frame(
    snapshots: pd.DataFrame,
    *,
    snapshot_dates: Sequence[pd.Timestamp | str] | None = None,
    require_complete_window: bool = True,
    require_prior_activity: bool = True,
) -> pd.DataFrame:
    """The rows a churn or CLV model is allowed to use.

    ``snapshot_date`` is normalised to ``datetime64`` on the way out so every downstream
    comparison against a boundary is a dtype-safe one. Parquet round-trips leave date columns
    in whatever DuckDB wrote, and a ``date``-vs-``timestamp`` mismatch silently compares
    unequal rather than raising.

    Set ``require_complete_window=False`` to score rows whose labels are right-censored. Their
    features are still valid -- only their labels are not -- which is exactly the case the
    snapshot SQL preserves those rows for.
    """
    if snapshots.empty:
        raise ValueError("customer_snapshots is empty.")

    frame = snapshots.copy()
    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"])

    if require_complete_window:
        frame = frame.loc[frame["is_label_window_complete"]]
    if require_prior_activity:
        frame = frame.loc[frame["was_active_in_prior_window"]]
    if snapshot_dates is not None:
        wanted = pd.DatetimeIndex(pd.to_datetime(list(snapshot_dates)))
        frame = frame.loc[frame["snapshot_date"].isin(wanted)]

    # Refund-only accounts have no purchase occasion to summarise, so recency, frequency and
    # monetary are all undefined for them. Phase 4 excludes the same 63 accounts; excluding
    # them here keeps the segmentation and the churn/CLV models on one population.
    frame = frame.loc[frame["frequency"] > 0]

    if frame.empty:
        raise ValueError(
            "No snapshot rows survive the population filters. Check that "
            "is_label_window_complete and was_active_in_prior_window are populated."
        )
    return frame.reset_index(drop=True)


def temporal_split(
    snapshots: pd.DataFrame,
    *,
    n_test_snapshots: int = TEST_SNAPSHOTS,
    require_prior_activity: bool = True,
    purge: bool = True,
) -> TemporalSplit:
    """Hold out the last ``n_test_snapshots`` complete snapshots as the test set.

    The boundary is derived from the data rather than hardcoded, so the split still behaves
    when the warehouse is rebuilt over a different date range.

    With ``purge`` (the default), training snapshots whose label window ends after the
    boundary are dropped; see the module docstring. The horizon is read from the
    ``label_horizon_days`` column, so frames without one are not purged.
    """
    dates = complete_snapshot_dates(snapshots)
    if len(dates) <= n_test_snapshots:
        raise ValueError(
            f"Cannot hold out {n_test_snapshots} snapshots from {len(dates)} complete "
            "snapshots; there would be nothing left to train on."
        )
    if n_test_snapshots < 1:
        raise ValueError("n_test_snapshots must be at least 1.")

    boundary = dates[-n_test_snapshots]
    frame = modelling_frame(snapshots, require_prior_activity=require_prior_activity)
    train = frame.loc[frame["snapshot_date"] < boundary]
    if purge:
        train = train.loc[label_window_end(train) <= boundary]
    test = frame.loc[frame["snapshot_date"] >= boundary]

    if train.empty or test.empty:
        raise ValueError(
            f"Temporal split at {boundary.date()} produced an empty "
            f"{'train' if train.empty else 'test'} set after population filters."
        )

    return TemporalSplit(
        train=train.reset_index(drop=True),
        test=test.reset_index(drop=True),
        boundary=pd.Timestamp(boundary),
        train_snapshots=_sorted_dates(train),
        test_snapshots=_sorted_dates(test),
    )


def label_window_end(frame: pd.DataFrame) -> pd.Series:
    """The first instant *after* each row's label window, or the snapshot date if unknown."""
    dates = pd.to_datetime(frame["snapshot_date"])
    if "label_horizon_days" not in frame.columns:
        return dates
    return dates + pd.to_timedelta(frame["label_horizon_days"].astype(int), unit="D")


def expanding_folds(
    frame: pd.DataFrame, *, n_folds: int = 3, purge: bool = True
) -> list[tuple[pd.Index, pd.Index]]:
    """Time-series cross-validation over snapshot dates, for tuning inside the training set.

    Fold ``i`` validates on one of the last ``n_folds`` snapshots and trains on every earlier
    snapshot whose label window closes by then. It is the same purge the outer split applies,
    so the hyperparameters are chosen under the conditions they will be judged under.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(frame["snapshot_date"]).unique()).sort_values()
    if len(dates) <= n_folds:
        raise ValueError(f"Need more than {n_folds} snapshots for {n_folds} folds.")
    snapshot = pd.to_datetime(frame["snapshot_date"])
    ends = label_window_end(frame)
    folds = []
    for validation_date in dates[-n_folds:]:
        train_mask = snapshot < validation_date
        if purge:
            train_mask &= ends <= validation_date
        train_index = frame.index[train_mask]
        validation_index = frame.index[snapshot == validation_date]
        if len(train_index) == 0:
            raise ValueError(f"Fold validating on {validation_date.date()} has no training rows.")
        folds.append((train_index, validation_index))
    return folds


def base_rate_by_snapshot(frame: pd.DataFrame) -> pd.DataFrame:
    """Population and churn rate per snapshot date.

    Pooled metrics hide the seasonal swing, so every model comparison in this project is
    reported alongside this table. A model that only looks better because its test window
    happened to be an easy quarter is caught here rather than in a headline number.
    """
    return (
        frame.assign(_churned=frame["churned"].astype(int))
        .groupby("snapshot_date", observed=True)
        .agg(customers=("customer_id", "size"), churn_rate=("_churned", "mean"))
        .reset_index()
        .sort_values("snapshot_date")
        .reset_index(drop=True)
    )


def _sorted_dates(frame: pd.DataFrame) -> tuple[pd.Timestamp, ...]:
    unique = pd.DatetimeIndex(pd.to_datetime(frame["snapshot_date"]).unique()).sort_values()
    return tuple(pd.Timestamp(value) for value in unique)
