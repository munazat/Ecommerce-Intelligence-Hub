"""The scoring bundle: every fitted model the API, dashboard and batch jobs need, in one place.

Saved as plain text and JSON -- LightGBM's own model format, calibrator steps, distribution
parameters, segment centroids -- and never pickled. A pickle ties the artifact to the exact
library versions that wrote it and executes code on load; these files can be diffed in a pull
request, read by a reviewer, and loaded by a container that shares nothing with the training
environment but the package itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hub.analytics.data import PROJECT_ROOT
from hub.features.engineering import build_features
from hub.models import segmentation as seg
from hub.models.clv_ml import ChurnModel, SpendModel
from hub.models.clv_probabilistic import (
    BGNBDParams,
    GammaGammaParams,
    ProbabilisticCLV,
)
from hub.models.explain import explain_customer

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models"

# Risk bands are cut on calibrated probability, not on rank, so "high" means the same thing
# next quarter as it does today even if the number of high-risk customers changes.
RISK_BANDS = ((0.0, 0.3, "low"), (0.3, 0.6, "medium"), (0.6, 1.01, "high"))

# The churn model is trained on customers who bought in the 90 days before a snapshot. Anyone
# silent for longer is outside that population, and on held-out months the model badly
# under-predicts their churn (0.65-0.71 against an observed 0.90-0.96 for customers silent over
# a year; ``churn.lapsed_calibration`` in reports/models.json). BG/NBD, which reads each
# customer's own purchase rhythm, tracks those customers closely, so it scores them instead.
ACTIVE_WINDOW_DAYS = 90


def is_active(snapshots: pd.DataFrame) -> np.ndarray:
    """True for customers inside the churn model's population: a purchase in the last 90 days."""
    if "was_active_in_prior_window" in snapshots.columns:
        return snapshots["was_active_in_prior_window"].fillna(False).to_numpy(dtype=bool)
    return snapshots["recency_days"].to_numpy(dtype=float) <= ACTIVE_WINDOW_DAYS


@dataclass
class SegmentAssigner:
    """Nearest-centroid assignment into the Phase 4 K-Means segments.

    K-Means assigns every point to its nearest centroid, so storing the scaler and the
    centroids reproduces the fitted labels exactly for the training customers and gives new
    customers the label K-Means itself would have given them.
    """

    features: tuple[str, ...]
    log_features: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    centroids: np.ndarray
    names: tuple[str, ...]

    @classmethod
    def fit(cls, frame: pd.DataFrame, labels: np.ndarray, names: dict[int, str]) -> SegmentAssigner:
        transformed = cls._transform(frame, seg.FEATURES, seg.LOG_FEATURES)
        mean, scale = transformed.mean(axis=0), transformed.std(axis=0, ddof=0)
        scaled = (transformed - mean) / scale
        clusters = sorted(names)
        centroids = np.vstack([scaled[labels == cluster].mean(axis=0) for cluster in clusters])
        return cls(
            features=tuple(seg.FEATURES),
            log_features=tuple(seg.LOG_FEATURES),
            mean=mean,
            scale=scale,
            centroids=centroids,
            names=tuple(names[cluster] for cluster in clusters),
        )

    @staticmethod
    def _transform(
        frame: pd.DataFrame, features: tuple[str, ...], log_features: tuple[str, ...]
    ) -> np.ndarray:
        data = frame.loc[:, list(features)].astype(float).copy()
        # The same imputation as segmentation.build_segment_frame: a single-purchase customer's
        # only observed gap is their tenure.
        data["avg_days_between_orders"] = data["avg_days_between_orders"].fillna(
            frame["tenure_days"].astype(float)
        )
        for column in log_features:
            data[column] = np.log1p(data[column].clip(lower=0.0))
        return data.to_numpy()

    def assign(self, frame: pd.DataFrame) -> np.ndarray:
        scaled = (self._transform(frame, self.features, self.log_features) - self.mean) / self.scale
        distance = ((scaled[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2)
        return np.asarray(self.names, dtype=object)[distance.argmin(axis=1)]

    def as_dict(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "log_features": list(self.log_features),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "centroids": self.centroids.tolist(),
            "names": list(self.names),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SegmentAssigner:
        return cls(
            features=tuple(payload["features"]),
            log_features=tuple(payload["log_features"]),
            mean=np.asarray(payload["mean"]),
            scale=np.asarray(payload["scale"]),
            centroids=np.asarray(payload["centroids"]),
            names=tuple(payload["names"]),
        )


def kept_share(snapshots: pd.DataFrame) -> np.ndarray:
    """Share of what a customer ordered that they kept: net revenue over gross, in [0, 1].

    The value models learn from gross order values, so an order cancelled minutes after it was
    placed still counts as spend. On the reference retailer one customer placed a £38,970 order
    and cancelled it three minutes later; their real spend was £649.50, yet the spend model saw
    a £13k average order. Scaling every forecast value by the share kept puts it back on a net
    basis, and a customer who kept nothing (net revenue zero or below) is worth nothing to a
    campaign, so they can never be recommended for a contact.
    """
    if not {"net_revenue", "gross_revenue"} <= set(snapshots.columns):
        return np.ones(len(snapshots))
    gross = snapshots["gross_revenue"].to_numpy(dtype=float)
    net = snapshots["net_revenue"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(gross > 0, net / gross, 0.0)
    return np.clip(np.nan_to_num(share, nan=0.0), 0.0, 1.0)


def risk_band(probability: np.ndarray) -> np.ndarray:
    bands = np.empty(len(probability), dtype=object)
    for low, high, name in RISK_BANDS:
        bands[(probability >= low) & (probability < high)] = name
    return bands


@dataclass
class ScoringBundle:
    churn: ChurnModel
    spend: SpendModel
    probabilistic: ProbabilisticCLV
    segments: SegmentAssigner
    metadata: dict[str, Any] = field(default_factory=dict)

    def score(self, snapshots: pd.DataFrame) -> pd.DataFrame:
        """Every customer-level prediction the product exposes, one row per input row."""
        probabilistic = self.probabilistic.score(snapshots)
        active = is_active(snapshots)
        p_churn = np.where(
            active,
            self.churn.predict_proba(snapshots),
            probabilistic["p_churn_bgnbd"].to_numpy(),
        )
        kept = kept_share(snapshots)
        spend = self.spend.predict(snapshots) * kept
        out = pd.DataFrame(index=snapshots.index)
        if "customer_id" in snapshots.columns:
            out["customer_id"] = snapshots["customer_id"].to_numpy()
        out["customer_state"] = np.where(active, "active", "lapsed")
        out["churn_source"] = np.where(active, "LightGBM", "BG/NBD")
        out["p_churn"] = p_churn
        out["risk_band"] = risk_band(p_churn)
        out["expected_spend_if_active"] = spend
        out["expected_revenue_90d"] = (1.0 - p_churn) * spend
        out["p_alive"] = probabilistic["p_alive"]
        out["expected_purchases_90d"] = probabilistic["expected_purchases"]
        out["clv_bgnbd_90d"] = probabilistic["clv_bgnbd"].to_numpy() * kept
        out["kept_share"] = kept
        out["segment"] = self.segments.assign(snapshots)
        return out

    def explain(self, snapshots: pd.DataFrame, *, n: int = 3) -> list[dict[str, object]]:
        contributions = self.churn.contributions(snapshots)
        features = build_features(snapshots)
        return [
            explain_customer(contributions.loc[index], features.loc[index], n=n)
            for index in snapshots.index
        ]

    def save(self, directory: Path = ARTIFACTS_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.churn.save(directory)
        self.spend.save(directory)
        (directory / "probabilistic.json").write_text(
            json.dumps(self.probabilistic.as_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (directory / "segments.json").write_text(
            json.dumps(self.segments.as_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (directory / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, default=str) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path = ARTIFACTS_DIR) -> ScoringBundle:
        if not (directory / "metadata.json").exists():
            raise FileNotFoundError(
                f"No model bundle in {directory}. Run `uv run python -m hub.models.train` first."
            )
        prob = json.loads((directory / "probabilistic.json").read_text(encoding="utf-8"))
        gamma = {key: prob["gamma_gamma"][key] for key in ("p", "q", "v")}
        return cls(
            churn=ChurnModel.load(directory),
            spend=SpendModel.load(directory),
            probabilistic=ProbabilisticCLV(
                bgnbd=BGNBDParams(**prob["bgnbd"]),
                gamma_gamma=GammaGammaParams(**gamma),
                fitted_on=pd.Timestamp(prob["fitted_on"]),
                n_customers=int(prob["n_customers"]),
            ),
            segments=SegmentAssigner.from_dict(
                json.loads((directory / "segments.json").read_text(encoding="utf-8"))
            ),
            metadata=json.loads((directory / "metadata.json").read_text(encoding="utf-8")),
        )
