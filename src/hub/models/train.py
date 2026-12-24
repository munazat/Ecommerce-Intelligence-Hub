"""Phase 5 runner: train, evaluate and ship the churn and CLV models.

One command does the whole job, in the order an auditor would want to check it:

1. **Evaluate** on a purged temporal split. Every model -- the recency rule, logistic
   regression, BG/NBD and LightGBM -- is scored on the same held-out snapshots, with paired
   bootstrap intervals on the differences that matter.
2. **Explain** the chosen model globally (mean |SHAP|) and check it per population slice,
   because a model that is good on average can still be useless for the customers a campaign
   actually targets.
3. **Survival** analysis of time-to-lapse from first-order covariates.
4. **Refit** the champion on every labelled snapshot available at the scoring date and score
   the current customer base. The bundle lands in ``artifacts/models`` and the scored table in
   ``artifacts/scored_customers.parquet``; both are small enough to commit, so the API and the
   dashboard run from a fresh clone without rebuilding the warehouse.

Every run is logged to MLflow (``mlruns/``, gitignored) with its parameters and metrics.

Usage:
    uv run python -m hub.models.train            # ~4 minutes
    uv run python -m hub.models.train --trials 5 # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from hub import __version__
from hub.analytics.data import GOLD_DIR, PROJECT_ROOT, load_table
from hub.analytics.segment_report import COLORS, _json_safe
from hub.evaluation import metrics, splits
from hub.features.engineering import BASE_FEATURES, build_features, linear_features
from hub.models import churn_survival, clv_ml, segmentation
from hub.models.clv_probabilistic import (
    ProbabilisticCLV,
    calibration_by_frequency,
    fit_probabilistic_clv,
    rfm_inputs,
)
from hub.models.explain import global_importance
from hub.models.scoring import ARTIFACTS_DIR, ScoringBundle, SegmentAssigner

REPORTS_DIR = PROJECT_ROOT / "reports"
SCORED_PATH = PROJECT_ROOT / "artifacts" / "scored_customers.parquet"
MLFLOW_URI = f"sqlite:///{(PROJECT_ROOT / 'mlruns' / 'mlflow.db').as_posix()}"

N_BOOTSTRAP = 1000
SEGMENT_SNAPSHOT = "2011-09-01"

LOGGER = logging.getLogger("hub.models.train")


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


def _probabilistic_for(frame_all: pd.DataFrame, date: pd.Timestamp) -> ProbabilisticCLV:
    """BG/NBD + Gamma-Gamma fitted on every buyer in one snapshot -- no labels involved."""
    snapshot = frame_all.loc[frame_all["snapshot_date"] == date]
    return fit_probabilistic_clv(snapshot)


def _lapsed_calibration(
    lapsed: pd.DataFrame, churn: clv_ml.ChurnModel, probabilistic: ProbabilisticCLV
) -> pd.DataFrame:
    """Mean predicted against actual churn for customers silent more than 90 days.

    The churn model is trained only on customers who bought in the 90 days before a snapshot,
    so it has never seen a customer silent for a year. This table is the evidence for scoring
    those customers with BG/NBD instead: held-out months, one row per silence bucket.
    """
    frame = pd.DataFrame(
        {
            "recency": pd.cut(
                lapsed["recency_days"],
                [90, 180, 365, np.inf],
                labels=["91-180 days", "181-365 days", "over 365 days"],
            ),
            "actual": lapsed["churned"].to_numpy(dtype=float),
            "lightgbm": churn.predict_proba(lapsed),
            "bgnbd": probabilistic.score(lapsed)["p_churn_bgnbd"].to_numpy(),
        }
    )
    table = frame.groupby("recency", observed=True).agg(
        customers=("actual", "size"),
        actual=("actual", "mean"),
        lightgbm=("lightgbm", "mean"),
        bgnbd=("bgnbd", "mean"),
    )
    total = pd.DataFrame(
        {
            "customers": [len(frame)],
            "actual": [frame["actual"].mean()],
            "lightgbm": [frame["lightgbm"].mean()],
            "bgnbd": [frame["bgnbd"].mean()],
            "brier_lightgbm": [metrics.brier(frame["actual"], frame["lightgbm"])],
            "brier_bgnbd": [metrics.brier(frame["actual"], frame["bgnbd"])],
        },
        index=pd.Index(["all lapsed"], name="recency"),
    )
    return pd.concat([table, total]).reset_index()


def _classification_row(name: str, y: np.ndarray, score: np.ndarray, *, is_probability: bool):
    row = {
        "model": name,
        "pr_auc": metrics.pr_auc(y, score),
        "roc_auc": metrics.roc_auc(y, score),
        "lift_top_decile": metrics.lift_at_fraction(y, score, fraction=0.10),
        "capture_top_20pct": float(
            metrics.cumulative_gains(y, score, fractions=(0.20,))["capture_rate"].iloc[0]
        ),
        "brier": metrics.brier(y, score) if is_probability else float("nan"),
        "mean_predicted": float(np.mean(score)) if is_probability else float("nan"),
    }
    return row


def _per_snapshot(test: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for date, index in test.groupby("snapshot_date").groups.items():
        position = test.index.get_indexer(index)
        y = test.loc[index, "churned"].to_numpy(dtype=float)
        row = {"snapshot_date": pd.Timestamp(date), "customers": len(index), "churn_rate": y.mean()}
        for name, score in scores.items():
            row[f"pr_auc_{name}"] = metrics.pr_auc(y, score[position])
        rows.append(row)
    return pd.DataFrame(rows)


def _slice_checks(test: pd.DataFrame, p_churn: np.ndarray, country: pd.Series) -> pd.DataFrame:
    """Performance per population slice: the model card's fairness and failure-mode table."""
    frame = test.assign(
        p_churn=p_churn,
        region=np.where(
            test["customer_id"].map(country).eq("United Kingdom"), "UK", "International"
        ),
        tenure_band=pd.cut(
            test["tenure_days"],
            [-1, 180, 365, 10_000],
            labels=["< 6 months", "6-12 months", "> 12 months"],
        ),
        frequency_band=pd.cut(
            test["frequency"], [0, 1, 4, 10_000], labels=["1 order", "2-4 orders", "5+ orders"]
        ),
    )
    rows = []
    for dimension in ("region", "tenure_band", "frequency_band"):
        for value, part in frame.groupby(dimension, observed=True):
            y = part["churned"].to_numpy(dtype=float)
            rows.append(
                {
                    "dimension": dimension,
                    "slice": str(value),
                    "customers": len(part),
                    "churn_rate": float(y.mean()),
                    "mean_predicted": float(part["p_churn"].mean()),
                    "calibration_gap": float(y.mean() - part["p_churn"].mean()),
                    "pr_auc": metrics.pr_auc(y, part["p_churn"].to_numpy()),
                    "roc_auc": metrics.roc_auc(y, part["p_churn"].to_numpy()),
                }
            )
    return pd.DataFrame(rows)


def _bootstrap(  # noqa: PLR0917 - mirrors paired_bootstrap_ci, read as one call
    name_a, name_b, y, a, b, statistic, metric
) -> dict[str, Any]:
    result = metrics.paired_bootstrap_ci(
        y,
        a,
        b,
        statistic=statistic,
        metric=metric,
        model_a=name_a,
        model_b=name_b,
        n_bootstrap=N_BOOTSTRAP,
    )
    return {
        "metric": metric,
        "model_a": name_a,
        "model_b": name_b,
        "score_a": result.score_a,
        "score_b": result.score_b,
        "difference": result.difference,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "excludes_zero": result.excludes_zero,
        "share_a_better": result.share_a_better,
    }


def _neg_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return -float(np.abs(predicted - actual).mean())


def _top20_share(actual: np.ndarray, predicted: np.ndarray) -> float:
    return metrics.captured_revenue_share(actual, predicted, fraction=0.20)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def _plot_calibration(tables: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=1, label="perfect")
    for index, (name, table) in enumerate(tables.items()):
        ax.plot(
            table["mean_predicted"],
            table["realised_rate"],
            marker="o",
            color=COLORS[index],
            label=name,
        )
    ax.set(
        xlabel="Mean predicted churn probability",
        ylabel="Realised churn rate",
        title="Calibration on held-out snapshots",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_gains(y: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> None:
    fractions = np.linspace(0.01, 1.0, 100)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=1, label="random")
    for index, (name, score) in enumerate(scores.items()):
        gains = metrics.cumulative_gains(y, score, fractions=tuple(fractions))
        ax.plot(gains["fraction"], gains["capture_rate"], color=COLORS[index], label=name)
    ax.set(
        xlabel="Share of customers contacted (highest risk first)",
        ylabel="Share of churners reached",
        title="Cumulative gains",
    )
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_bgnbd_holdout(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["actual"], width=0.4, color=COLORS[0], label="actual")
    ax.bar(x + 0.2, table["predicted"], width=0.4, color=COLORS[4], label="BG/NBD predicted")
    ax.set_xticks(x, table["label"])
    ax.set(
        xlabel="Repeat purchases before the snapshot",
        ylabel="Mean purchases in next 90 days",
        title="BG/NBD holdout validation",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_importance(table: pd.DataFrame, path: Path) -> None:
    top = table.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.barh(top["description"], top["mean_abs_contribution"], color=COLORS[0])
    ax.set(xlabel="Mean |SHAP| (log-odds)", title="What drives churn risk")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_comparison(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for ax, column, title in (
        (axes[0], "pr_auc", "PR-AUC (higher is better)"),
        (axes[1], "lift_top_decile", "Top-decile lift"),
    ):
        ax.barh(table["model"], table[column], color=[COLORS[i] for i in range(len(table))])
        ax.set_title(title)
        for y, value in enumerate(table[column]):
            ax.text(value, y, f" {value:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_survival(km: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for index, (group, part) in enumerate(km.groupby("group", sort=False)):
        ax.step(part["day"], part["survival"], where="post", color=COLORS[index], label=group)
        ax.fill_between(
            part["day"],
            part["ci_low"],
            part["ci_high"],
            step="post",
            alpha=0.15,
            color=COLORS[index],
        )
    ax.set(
        xlabel="Days since first purchase",
        ylabel="Share still active (no 90-day lapse)",
        title="Kaplan-Meier: time to first lapse",
        ylim=(0, 1),
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# MLflow
# --------------------------------------------------------------------------------------


def _log_mlflow(run_name: str, params: dict[str, Any], scores: dict[str, float], artifacts=()):
    (PROJECT_ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("churn-clv")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({key: value for key, value in params.items() if value is not None})
        mlflow.log_metrics(
            {key: float(value) for key, value in scores.items() if np.isfinite(value)}
        )
        for artifact in artifacts:
            mlflow.log_artifact(str(artifact))


def score_current(
    bundle: ScoringBundle,
    every_buyer: pd.DataFrame,
    scoring_date: pd.Timestamp,
    country: pd.Series,
    path: Path = SCORED_PATH,
) -> pd.DataFrame:
    """Score every buyer at the scoring date and write the table the API and dashboard serve.

    Every model input is kept alongside the scores, so any consumer can re-explain a row
    without going back to the warehouse.
    """
    current = every_buyer.loc[every_buyer["snapshot_date"] == scoring_date].reset_index(drop=True)
    scored = bundle.score(current)
    keep = [*BASE_FEATURES, "snapshot_date", "first_invoice_date", "last_invoice_date"]
    scored = pd.concat(
        [scored, current.loc[:, keep], build_features(current)[["overdue_ratio"]]], axis=1
    )
    scored["country"] = scored["customer_id"].map(country)
    path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(path, index=False)
    return scored


def rescore(gold_dir: Path = GOLD_DIR, artifacts_dir: Path = ARTIFACTS_DIR) -> pd.DataFrame:
    """Re-score the current base with the saved bundle, without retraining."""
    snapshots = load_table("customer_snapshots", gold_dir)
    country = load_table("dim_customer", gold_dir).set_index("customer_id")["country"]
    every_buyer = splits.modelling_frame(
        snapshots, require_complete_window=False, require_prior_activity=False
    )
    bundle = ScoringBundle.load(artifacts_dir)
    scoring_date = pd.Timestamp(bundle.metadata["scoring_date"])
    return score_current(bundle, every_buyer, scoring_date, country)


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------


def run(  # noqa: PLR0915 - a linear runner; each step is commented and in order
    *,
    n_trials: int = 40,
    gold_dir: Path = GOLD_DIR,
    reports_dir: Path = REPORTS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    started = time.time()
    tables_dir, figures_dir = reports_dir / "tables", reports_dir / "figures"
    for directory in (tables_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    snapshots = load_table("customer_snapshots", gold_dir)
    orders = load_table("fact_orders", gold_dir)
    country = load_table("dim_customer", gold_dir).set_index("customer_id")["country"]
    every_buyer = splits.modelling_frame(
        snapshots, require_complete_window=False, require_prior_activity=False
    )

    # ---- 1. Evaluation on the purged temporal split ---------------------------------------
    split = splits.temporal_split(snapshots)
    train, test = split.train, split.test
    y = test["churned"].to_numpy(dtype=float)
    LOGGER.info("split: %d train rows, %d test rows", len(train), len(test))

    probabilistic = _probabilistic_for(every_buyer, split.boundary)
    bg = probabilistic.score(test)

    tuning = clv_ml.tune_churn(train, n_trials=n_trials)
    churn = clv_ml.fit_churn_model(train, tuning)
    p_lgbm = churn.predict_proba(test)
    calibrated = {
        method: clv_ml.fit_churn_model(train, tuning, calibration=method).predict_proba(test)
        for method in ("platt", "isotonic")
    }
    logistic = clv_ml.fit_logistic(train)
    p_logistic = logistic.predict_proba(linear_features(test))[:, 1]
    rule = clv_ml.recency_rule(test)

    classification = pd.DataFrame(
        [
            _classification_row("Recency rule", y, rule, is_probability=False),
            _classification_row("Logistic regression", y, p_logistic, is_probability=True),
            _classification_row("BG/NBD", y, bg["p_churn_bgnbd"].to_numpy(), is_probability=True),
            _classification_row("LightGBM", y, p_lgbm, is_probability=True),
        ]
    )
    calibration_ablation = pd.DataFrame(
        [
            {
                "calibration": "none (shipped)",
                "brier": metrics.brier(y, p_lgbm),
                "pr_auc": metrics.pr_auc(y, p_lgbm),
                "mean_predicted": float(p_lgbm.mean()),
            },
            *[
                {
                    "calibration": method,
                    "brier": metrics.brier(y, score),
                    "pr_auc": metrics.pr_auc(y, score),
                    "mean_predicted": float(score.mean()),
                }
                for method, score in calibrated.items()
            ],
        ]
    )
    classification.to_csv(tables_dir / "churn_model_comparison.csv", index=False)

    # Customers silent for more than 90 days sit outside the churn model's training population;
    # production scores them with BG/NBD, and this held-out comparison is why.
    lapsed = every_buyer.loc[
        every_buyer["snapshot_date"].isin(test["snapshot_date"].unique())
        & every_buyer["is_label_window_complete"].astype(bool)
        & ~every_buyer["was_active_in_prior_window"].astype(bool)
        & (every_buyer["frequency"] > 0)
    ].reset_index(drop=True)
    lapsed_calibration = _lapsed_calibration(lapsed, churn, probabilistic)
    lapsed_calibration.to_csv(tables_dir / "churn_lapsed_calibration.csv", index=False)

    comparisons = [
        _bootstrap("LightGBM", "BG/NBD", y, p_lgbm, bg["p_churn_bgnbd"], metrics.pr_auc, "pr_auc"),
        _bootstrap(
            "LightGBM", "Logistic regression", y, p_lgbm, p_logistic, metrics.pr_auc, "pr_auc"
        ),
        _bootstrap("LightGBM", "Recency rule", y, p_lgbm, rule, metrics.pr_auc, "pr_auc"),
        _bootstrap(
            "LightGBM",
            "BG/NBD",
            y,
            p_lgbm,
            bg["p_churn_bgnbd"],
            lambda t, s: -metrics.brier(t, s),
            "neg_brier",
        ),
    ]

    per_snapshot = _per_snapshot(
        test,
        {"lightgbm": p_lgbm, "bgnbd": bg["p_churn_bgnbd"].to_numpy(), "logistic": p_logistic},
    )
    per_snapshot.to_csv(tables_dir / "churn_per_snapshot.csv", index=False)

    calibration_tables = {
        "LightGBM": metrics.calibration_table(y, p_lgbm),
        "BG/NBD": metrics.calibration_table(y, bg["p_churn_bgnbd"].to_numpy()),
        "Logistic regression": metrics.calibration_table(y, p_logistic),
    }
    gains = metrics.cumulative_gains(y, p_lgbm)

    # Revenue: hurdle model against BG/NBD x Gamma-Gamma and a run-rate rule.
    spend = clv_ml.fit_spend_model(train)
    actual_revenue = test["future_revenue"].clip(lower=0).to_numpy(dtype=float)
    revenue_scores = {
        "Run-rate rule": clv_ml.run_rate_revenue(test),
        "BG/NBD x Gamma-Gamma": bg["clv_bgnbd"].to_numpy(),
        "LightGBM hurdle": (1.0 - p_lgbm) * spend.predict(test),
    }
    revenue = pd.DataFrame(
        [
            {
                "model": name,
                **metrics.regression_metrics(actual_revenue, predicted),
                "captured_top_20pct": metrics.captured_revenue_share(actual_revenue, predicted),
                "total_predicted": float(predicted.sum()),
                "total_actual": float(actual_revenue.sum()),
            }
            for name, predicted in revenue_scores.items()
        ]
    )
    revenue.to_csv(tables_dir / "clv_model_comparison.csv", index=False)
    revenue_comparisons = [
        _bootstrap(
            "LightGBM hurdle",
            "BG/NBD x Gamma-Gamma",
            actual_revenue,
            revenue_scores["LightGBM hurdle"],
            revenue_scores["BG/NBD x Gamma-Gamma"],
            _neg_mae,
            "neg_mae",
        ),
        _bootstrap(
            "LightGBM hurdle",
            "BG/NBD x Gamma-Gamma",
            actual_revenue,
            revenue_scores["LightGBM hurdle"],
            revenue_scores["BG/NBD x Gamma-Gamma"],
            _top20_share,
            "captured_top_20pct",
        ),
    ]

    holdout = calibration_by_frequency(
        test["future_orders"], bg["expected_purchases"], rfm_inputs(test)["x"]
    )
    holdout.to_csv(tables_dir / "bgnbd_holdout.csv", index=False)

    # ---- 2. Explanation and slice checks ----------------------------------------------
    contributions = churn.contributions(test)
    importance = global_importance(contributions)
    importance.to_csv(tables_dir / "churn_feature_importance.csv", index=False)
    slices = _slice_checks(test, p_lgbm, country)
    slices.to_csv(tables_dir / "churn_slice_checks.csv", index=False)

    # ---- 3. Survival -------------------------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lifetimes, survival = churn_survival.analyse(orders)
    survival.km_table.to_csv(tables_dir / "survival_km.csv", index=False)
    survival.cox_summary.to_csv(tables_dir / "survival_cox.csv")

    # ---- 4. Production refit -------------------------------------------------------------
    scoring_date = pd.Timestamp(every_buyer["snapshot_date"].max())
    labelled = splits.modelling_frame(snapshots)
    production_train = labelled.loc[splits.label_window_end(labelled) <= scoring_date]
    # Same hyperparameters and round count as the evaluated model; only the data window moves.
    production_churn = clv_ml.fit_churn_model(production_train.reset_index(drop=True), tuning)
    production_spend = clv_ml.fit_spend_model(production_train)
    production_probabilistic = _probabilistic_for(every_buyer, scoring_date)

    segment_frame = segmentation.build_segment_frame(snapshots, SEGMENT_SNAPSHOT)
    prepared = segmentation.prepare_matrix(segment_frame)
    segment_fit = segmentation.fit_model(prepared.scaled, "kmeans", 5)
    names = segmentation.name_segments(
        segmentation.profile_segments(segment_frame, segment_fit.labels), segment_frame
    )
    assigner = SegmentAssigner.fit(segment_frame, segment_fit.labels, names)

    metadata = {
        "package_version": __version__,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "scoring_date": str(scoring_date.date()),
        "data_through": str(orders["invoice_date"].max().date()),
        "training_snapshots": [
            str(production_train["snapshot_date"].min().date()),
            str(production_train["snapshot_date"].max().date()),
        ],
        "training_rows": len(production_train),
        "segment_snapshot": SEGMENT_SNAPSHOT,
        "evaluation": {
            "boundary": str(split.boundary.date()),
            "pr_auc": metrics.pr_auc(y, p_lgbm),
            "brier": metrics.brier(y, p_lgbm),
            "test_base_rate": split.test_base_rate,
        },
    }
    bundle = ScoringBundle(
        churn=production_churn,
        spend=production_spend,
        probabilistic=production_probabilistic,
        segments=assigner,
        metadata=_json_safe(metadata),
    )
    bundle.save(artifacts_dir)

    scored = score_current(bundle, every_buyer, scoring_date, country)

    # ---- Figures --------------------------------------------------------------------------
    _plot_calibration(calibration_tables, figures_dir / "churn_calibration.png")
    _plot_gains(
        y,
        {"LightGBM": p_lgbm, "BG/NBD": bg["p_churn_bgnbd"].to_numpy(), "Recency rule": rule},
        figures_dir / "churn_gains.png",
    )
    _plot_bgnbd_holdout(holdout, figures_dir / "bgnbd_holdout.png")
    _plot_importance(importance, figures_dir / "churn_shap_importance.png")
    _plot_comparison(classification, figures_dir / "churn_model_comparison.png")
    _plot_survival(survival.km_table, figures_dir / "survival_km.png")

    # The worked example is the kind of customer a retention team would actually call: an
    # established, valuable account the model now flags as high risk.
    established = (test["frequency"] >= 5) & (test["gross_revenue"] > 2000)
    example_index = int(np.argmax(np.where(established, p_lgbm, -1.0)))
    example = ScoringBundle.explain(bundle, test.iloc[[example_index]])[0]

    result = {
        "split": {
            "boundary": split.boundary,
            "train_snapshots": [split.train_snapshots[0], split.train_snapshots[-1]],
            "n_train_snapshots": len(split.train_snapshots),
            "test_snapshots": list(split.test_snapshots),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_base_rate": split.train_base_rate,
            "test_base_rate": split.test_base_rate,
            "purged": True,
        },
        "tuning": {
            "n_trials": tuning.n_trials,
            "cv_folds": clv_ml.N_FOLDS,
            "cv_pr_auc": tuning.cv_pr_auc,
            "rounds": tuning.rounds,
            "params": {k: v for k, v in tuning.params.items() if k not in clv_ml.BASE_PARAMS},
        },
        "probabilistic": probabilistic.as_dict(),
        "churn": {
            "comparison": classification.to_dict(orient="records"),
            "bootstrap": comparisons,
            "calibration_ablation": calibration_ablation.to_dict(orient="records"),
            "per_snapshot": per_snapshot.to_dict(orient="records"),
            "calibration": {k: v.to_dict(orient="records") for k, v in calibration_tables.items()},
            "gains": gains.to_dict(orient="records"),
            "slices": slices.to_dict(orient="records"),
            "feature_importance": importance.to_dict(orient="records"),
            "example_explanation": example,
            "lapsed_calibration": lapsed_calibration.to_dict(orient="records"),
        },
        "revenue": {
            "comparison": revenue.to_dict(orient="records"),
            "bootstrap": revenue_comparisons,
            "bgnbd_holdout": holdout.to_dict(orient="records"),
        },
        "survival": {
            "customers": len(lifetimes),
            "lapsed_share": float(lifetimes["event"].mean()),
            "lapsed_after_first_order": float(
                (lifetimes["event"] & (lifetimes["duration_days"] < 1)).mean()
            ),
            "median_days_by_first_order": survival.median_survival_days,
            "logrank_p": survival.logrank_p,
            "cox": survival.cox_summary.reset_index().to_dict(orient="records"),
            "concordance": survival.concordance,
            "ph_test": survival.ph_test.reset_index(names="covariate").to_dict(orient="records"),
            "ph_violations": survival.ph_violations,
        },
        "production": {
            **metadata,
            "scored_customers": len(scored),
            "risk_bands": scored["risk_band"].value_counts().to_dict(),
            "expected_revenue_90d": float(scored["expected_revenue_90d"].sum()),
            "revenue_at_risk_90d": float(
                (scored["p_churn"] * scored["expected_spend_if_active"]).sum()
            ),
        },
        "runtime_seconds": time.time() - started,
    }
    result = _json_safe(result)
    (reports_dir / "models.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    if log_to_mlflow:
        for _, row in classification.iterrows():
            _log_mlflow(
                f"churn-{row['model']}",
                {"task": "churn", "boundary": str(split.boundary.date())}
                | (result["tuning"]["params"] if row["model"] == "LightGBM" else {}),
                {key: row[key] for key in ("pr_auc", "roc_auc", "lift_top_decile", "brier")},
            )
        for _, row in revenue.iterrows():
            _log_mlflow(
                f"revenue-{row['model']}",
                {"task": "revenue_90d", "boundary": str(split.boundary.date())},
                {
                    key: row[key]
                    for key in ("mae", "rmse", "bias", "spearman", "captured_top_20pct")
                },
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--score-only", action="store_true", help="Re-score with the saved bundle; no training."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[train] %(message)s")
    if args.score_only:
        scored = rescore()
        print(f"[train] re-scored {len(scored):,} customers with the saved bundle")
        return

    result = run(n_trials=args.trials, log_to_mlflow=not args.no_mlflow)
    print("[train] churn, held-out snapshots", result["split"]["test_snapshots"][0][:10], "onward")
    for row in result["churn"]["comparison"]:
        print(
            f"  {row['model']:<22} PR-AUC {row['pr_auc']:.3f}"
            f"  lift@10% {row['lift_top_decile']:.2f}"
            f"  Brier {row['brier'] if row['brier'] is not None else float('nan'):.3f}"
        )
    for row in result["revenue"]["comparison"]:
        print(
            f"  {row['model']:<22} MAE £{row['mae']:,.0f}  Spearman {row['spearman']:.3f}"
            f"  top-20% capture {row['captured_top_20pct']:.1%}"
        )
    print(
        f"[train] scored {result['production']['scored_customers']:,} customers "
        f"in {result['runtime_seconds']:.0f}s"
    )


if __name__ == "__main__":
    main()
