"""Monitoring runner: drift between the evaluation boundary and the current scoring date.

The reference window is the population at the evaluation boundary (2011-06-01), the last
point at which the model's performance was measured on held-out data. The current window is
the scoring date (2011-12-01). Both are scored with the production bundle, so the prediction
comparison isolates population change from model change.

Usage:
    uv run python -m hub.monitoring.report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hub.analytics.data import GOLD_DIR, PROJECT_ROOT, load_table
from hub.analytics.segment_report import _json_safe
from hub.evaluation import splits
from hub.features.engineering import FEATURES, build_features
from hub.models.scoring import ScoringBundle
from hub.monitoring.drift import build_report, render_html

REPORTS_DIR = PROJECT_ROOT / "reports"
# The calendar month is constant within a window and differs between any two windows by
# construction; it cannot "drift", so it is not monitored.
MONITORED = [feature for feature in FEATURES if feature != "snapshot_month"]


def run(gold_dir: Path = GOLD_DIR, reports_dir: Path = REPORTS_DIR) -> dict:
    bundle = ScoringBundle.load()
    models = json.loads((reports_dir / "models.json").read_text(encoding="utf-8"))
    reference_date = pd.Timestamp(models["split"]["boundary"])
    current_date = pd.Timestamp(bundle.metadata["scoring_date"])

    snapshots = load_table("customer_snapshots", gold_dir)
    buyers = splits.modelling_frame(
        snapshots, require_complete_window=False, require_prior_activity=False
    )

    def window(date: pd.Timestamp) -> pd.DataFrame:
        frame = buyers.loc[buyers["snapshot_date"] == date].reset_index(drop=True)
        return pd.concat([build_features(frame), bundle.score(frame)[["p_churn"]]], axis=1)

    performance = pd.DataFrame(models["churn"]["per_snapshot"])[
        ["snapshot_date", "customers", "churn_rate", "pr_auc_lightgbm", "pr_auc_bgnbd"]
    ]
    performance["snapshot_date"] = pd.to_datetime(performance["snapshot_date"])
    report = build_report(
        window(reference_date),
        window(current_date),
        MONITORED,
        reference_label=f"{reference_date.date()} (evaluation boundary)",
        current_label=f"{current_date.date()} (scoring date)",
        performance=performance,
    )
    (reports_dir / "monitoring.html").write_text(render_html(report), encoding="utf-8")
    output = _json_safe(
        {
            "reference": report.reference_label,
            "current": report.current_label,
            "prediction": report.prediction,
            "major_features": report.major_features,
            "retrain_recommended": report.retrain_recommended,
            "features": report.features.to_dict(orient="records"),
        }
    )
    (reports_dir / "monitoring.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return output


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    output = run()
    prediction = output["prediction"]
    print(
        f"[monitoring] churn score PSI {prediction['psi']:.3f} ({prediction['severity']}); "
        f"mean {prediction['reference_mean']:.1%} -> {prediction['current_mean']:.1%}"
    )
    print(f"[monitoring] major input shifts: {', '.join(output['major_features']) or 'none'}")
    print(f"[monitoring] retrain recommended: {output['retrain_recommended']}")


if __name__ == "__main__":
    main()
