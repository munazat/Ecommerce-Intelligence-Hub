"""Tests for drift statistics and the monitoring report."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hub.monitoring import drift


def test_psi_is_zero_for_identical_and_large_for_shifted_distributions() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 20_000)

    assert drift.psi(reference, reference) == pytest.approx(0.0, abs=1e-9)
    assert drift.psi(reference, rng.normal(0, 1, 20_000)) < drift.PSI_MODERATE
    assert drift.psi(reference, rng.normal(1.0, 1, 20_000)) > drift.PSI_MAJOR


def test_psi_flags_a_distribution_that_empties_a_bin() -> None:
    reference = np.arange(1000, dtype=float)
    assert drift.psi(reference, np.full(500, 999.0)) > drift.PSI_MAJOR


def test_psi_ignores_missing_values_and_handles_empty_input() -> None:
    values = np.array([1.0, 2.0, np.nan, 3.0] * 50)
    assert drift.psi(values, values) == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(drift.psi(np.array([]), values))


@pytest.mark.parametrize(
    ("value", "label"), [(0.05, "stable"), (0.12, "moderate"), (0.4, "major"), (np.nan, "unknown")]
)
def test_severity_thresholds(value: float, label: str) -> None:
    assert drift.severity(value) == label


def _frames(shift: float, n: int = 4000) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1)

    def frame(offset: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "a": rng.normal(offset, 1, n),
                "b": rng.normal(offset, 1, n),
                "c": rng.normal(offset, 1, n),
                "stable": rng.normal(0, 1, n),
                "p_churn": 1 / (1 + np.exp(-rng.normal(offset, 1, n))),
            }
        )

    return frame(0.0), frame(shift)


def test_report_recommends_retraining_only_on_broad_or_prediction_drift() -> None:
    reference, same = _frames(0.0)
    quiet = drift.build_report(reference, same, ["a", "b", "c", "stable"])
    assert not quiet.retrain_recommended
    assert quiet.major_features == []

    reference, shifted = _frames(1.5)
    loud = drift.build_report(reference, shifted, ["a", "b", "c", "stable"])
    assert loud.retrain_recommended
    assert set(loud.major_features) == {"a", "b", "c"}
    assert loud.features.iloc[-1]["feature"] == "stable"


def test_html_report_is_self_contained_and_escapes_names() -> None:
    reference, shifted = _frames(1.0)
    reference = reference.rename(columns={"a": "<script>"})
    shifted = shifted.rename(columns={"a": "<script>"})
    report = drift.build_report(reference, shifted, ["<script>", "b"])
    page = drift.render_html(report)

    assert page.startswith("<!DOCTYPE html>")
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "Retraining recommended" in page or "No retraining trigger" in page
