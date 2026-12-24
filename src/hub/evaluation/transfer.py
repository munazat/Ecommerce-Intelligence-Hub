"""Does the client path work on a shop it was never trained on?

Every model in this project was built on one UK wholesaler. A buyer's first fair question is
"show me a shop it was not trained on", so this benchmark runs a second, unrelated real
retailer through the exact path an uploaded export takes (``standardise`` then ``analyse``)
and compares what the brief would have said with what happened next.

The second retailer is CDNOW, an online music shop: 23,570 customers who first bought in early
1997, with every purchase to mid-1998 (Fader & Hardie's public research extract). At four dates
the export is cut, the brief's numbers are computed from the history before the cut, and they
are checked against the following 90 days:

* **Revenue.** Expected 90-day revenue shown to the client, against actual revenue from the
  same customers. The previous path, which used the reference retailer's spend model in
  pounds, is reported next to it, because that is the mistake this benchmark caught.
* **Ranking.** For customers who bought in the 90 days before the cut (the population the
  transferred churn model is used on), ROC-AUC of churn risk against "no order in the next 90
  days", next to the recency rule a CRM team would use without a model.

CDNOW is old and its customers all joined within three months, so the error sizes here say
the client path can fail or hold up on another business; they are not a forecast of the error
for a modern store.

    uv run python -m hub.evaluation.transfer
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from hub.analytics.data import PROJECT_ROOT
from hub.evaluation import metrics
from hub.features.online import point_in_time_features
from hub.models.scoring import ScoringBundle
from hub.onboarding import analyse, standardise

LOGGER = logging.getLogger("hub.evaluation.transfer")

CDNOW_URL = "https://www.brucehardie.com/datasets/CDNOW_master.zip"
CDNOW_DIR = PROJECT_ROOT / "data" / "raw" / "cdnow"
REPORT_PATH = PROJECT_ROOT / "reports" / "transfer_cdnow.json"
CUTOFFS = ("1997-07-01", "1997-10-01", "1998-01-01", "1998-04-01")
HORIZON_DAYS = 90


def load_cdnow(directory: Path = CDNOW_DIR) -> pd.DataFrame:
    """CDNOW purchases as an order export: customer, order id, date, quantity, amount (USD)."""
    path = directory / "CDNOW_master.txt"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        LOGGER.info("downloading %s", CDNOW_URL)
        response = requests.get(CDNOW_URL, timeout=120)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extract("CDNOW_master.txt", directory)
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["customer", "date", "quantity", "amount"],
        dtype={"customer": str, "date": str},
    )
    # One row is one purchase occasion; give each its own order id.
    frame["order_id"] = frame["customer"] + "-" + frame["date"] + "-" + frame.index.astype(str)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d")
    return frame


MAPPING = {
    "invoice_no": "order_id",
    "invoice_date": "date",
    "customer_id": "customer",
    "quantity": "quantity",
    "revenue": "amount",
}


def evaluate_cutoff(
    orders: pd.DataFrame, cutoff: pd.Timestamp, bundle: ScoringBundle
) -> dict[str, Any]:
    history = orders.loc[orders["date"] < cutoff]
    future = orders.loc[
        (orders["date"] >= cutoff) & (orders["date"] < cutoff + pd.Timedelta(days=HORIZON_DAYS))
    ]
    standardised = standardise(history, MAPPING, currency="USD")
    analysis = analyse(
        standardised.lines, bundle, as_of=cutoff, customer_keys=standardised.customer_keys
    )
    customers = analysis.customers

    # The previous path: the reference spend model applied to raw dollar features.
    features = point_in_time_features(standardised.lines, cutoff)
    features = features.loc[features["frequency"] > 0].reset_index(drop=True)
    previous = float(bundle.score(features)["expected_revenue_90d"].sum())

    bought = set(future["customer"])
    churned = ~customers["customer_key"].isin(bought).to_numpy()
    active = (customers["customer_state"] == "active").to_numpy()
    actual = float(future["amount"].sum())
    shown = float(customers["expected_revenue_90d"].sum())
    return {
        "cutoff": str(cutoff.date()),
        "customers": len(customers),
        "active_customers": int(active.sum()),
        "actual_revenue_90d": actual,
        "shown_revenue_90d": shown,
        "shown_to_actual": shown / actual,
        "previous_revenue_90d": previous,
        "previous_to_actual": previous / actual,
        "roc_auc_active": metrics.roc_auc(churned[active], customers.loc[active, "p_churn"]),
        "roc_auc_active_recency_rule": metrics.roc_auc(
            churned[active], customers.loc[active, "recency_days"]
        ),
        "observed_churn_lapsed": float(churned[~active].mean()) if (~active).any() else None,
        "predicted_churn_lapsed": float(customers.loc[~active, "p_churn"].mean())
        if (~active).any()
        else None,
        "recommended_contacts": int(customers["contact"].sum()),
        "warnings": analysis.warnings,
    }


def run(report_path: Path = REPORT_PATH) -> dict[str, Any]:
    orders = load_cdnow()
    bundle = ScoringBundle.load()
    rows = [evaluate_cutoff(orders, pd.Timestamp(cutoff), bundle) for cutoff in CUTOFFS]
    ratios = np.array([row["shown_to_actual"] for row in rows])
    result = {
        "dataset": "CDNOW master (Fader & Hardie), online music retailer, USD, 1997-1998",
        "source": CDNOW_URL,
        "horizon_days": HORIZON_DAYS,
        "cutoffs": rows,
        "summary": {
            "shown_to_actual_min": float(ratios.min()),
            "shown_to_actual_max": float(ratios.max()),
            "previous_to_actual_min": float(min(row["previous_to_actual"] for row in rows)),
            "previous_to_actual_max": float(max(row["previous_to_actual"] for row in rows)),
            "roc_auc_active_mean": float(np.mean([row["roc_auc_active"] for row in rows])),
            "roc_auc_recency_rule_mean": float(
                np.mean([row["roc_auc_active_recency_rule"] for row in rows])
            ),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[transfer] %(message)s")
    result = run()
    for row in result["cutoffs"]:
        print(
            f"{row['cutoff']}: actual {row['actual_revenue_90d']:>9,.0f}  "
            f"shown {row['shown_revenue_90d']:>9,.0f} ({row['shown_to_actual']:.2f}x)  "
            f"previous {row['previous_revenue_90d']:>10,.0f} ({row['previous_to_actual']:.2f}x)  "
            f"AUC {row['roc_auc_active']:.3f} vs rule {row['roc_auc_active_recency_rule']:.3f}"
        )


if __name__ == "__main__":
    main()
