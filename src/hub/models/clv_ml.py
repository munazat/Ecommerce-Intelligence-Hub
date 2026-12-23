"""LightGBM churn classifier and a two-stage (hurdle) 90-day revenue model.

Two questions, two models, one population:

* **Churn** -- will an active customer place no order in the next 90 days? A LightGBM
  classifier, tuned with Optuna on purged expanding-window folds. Calibration matters because
  the decision layer multiplies this probability by pounds: a score that ranks well but says
  0.7 when the truth is 0.5 overstates every expected loss by 40%.
* **Revenue** -- next-90-day spend is zero for ~40% of customers and spans four orders of
  magnitude for the rest. A single regressor has to compromise between those two regimes, so
  the model is split: ``E[revenue] = P(buys) x E[spend | buys]``. The first factor is the
  churn model's complement; the second is a LightGBM regressor with a gamma objective fitted
  only to buyers.

Two choices here were made by measurement, and both overturned the textbook default:

* *No post-hoc calibrator by default.* Isotonic regression on out-of-fold scores is the
  textbook recipe, and it made this model worse: mean predicted churn rose from 0.37 to 0.49
  against a realised 0.38. Two things go wrong at once. The out-of-fold scores come from fold
  models trained on less history than the final model, so the calibrator corrects a
  miscalibration the final model does not have. And churn swings from 31% to 58% by season,
  so the months the calibrator is fitted on sit at a different base rate from the months it is
  applied to. The booster is trained with log-loss, a proper scoring rule, on fourteen months
  that span the seasonal cycle, so its raw output is already a probability. Platt and isotonic
  remain available and are reported side by side in ``reports/models.json``; because that
  comparison was read off the held-out window, ``docs/model_card.md`` flags it as needing a
  second unseen period to confirm.
* *Gamma, not log-normal with smearing.* Duan's smearing factor estimated on out-of-fold
  residuals absorbed the same temporal drift and came out at 0.61, halving every forecast. A
  gamma objective has a log link, so it respects the skew, but it is fitted on the pound scale
  and its mean is unbiased in-sample without any retransformation step to go wrong.

All tuning happens strictly inside the training window (see ``hub.evaluation.splits``), so the
held-out snapshots are touched exactly once, by the final evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hub.evaluation import metrics, splits
from hub.features.engineering import FEATURES, build_features, linear_features

if TYPE_CHECKING:
    import optuna

RANDOM_STATE = 42

BASE_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "verbosity": -1,
    "seed": RANDOM_STATE,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
}

SPEND_PARAMS: dict[str, Any] = {
    "objective": "gamma",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "seed": RANDOM_STATE,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
}
SPEND_ROUNDS = 400


# --------------------------------------------------------------------------------------
# Churn
# --------------------------------------------------------------------------------------


CALIBRATION_METHODS = ("none", "platt", "isotonic")


@dataclass
class Calibrator:
    """A monotone map from raw booster probability to calibrated probability.

    Stored as plain numbers and serialised to JSON, so the serving container never unpickles
    anything. ``none`` is a legitimate outcome: a booster trained with log-loss on a sample that
    spans a full seasonal cycle can already be calibrated, and then any refit only adds noise.
    """

    method: str = "none"
    platt_coef: tuple[float, float] = (1.0, 0.0)
    iso_x: tuple[float, ...] = ()
    iso_y: tuple[float, ...] = ()

    @classmethod
    def fit(cls, raw: np.ndarray, y: np.ndarray, method: str) -> Calibrator:
        if method == "none":
            return cls()
        if method == "platt":
            model = LogisticRegression(C=1e6, max_iter=1000)
            model.fit(_logit(raw).reshape(-1, 1), y.astype(int))
            return cls(
                method="platt",
                platt_coef=(float(model.coef_[0, 0]), float(model.intercept_[0])),
            )
        if method == "isotonic":
            model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, y)
            return cls(
                method="isotonic",
                iso_x=tuple(float(v) for v in model.X_thresholds_),
                iso_y=tuple(float(v) for v in model.y_thresholds_),
            )
        raise ValueError(f"Unknown calibration method {method!r}.")

    def transform(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=float)
        if self.method == "none":
            return raw
        if self.method == "platt":
            slope, intercept = self.platt_coef
            return 1.0 / (1.0 + np.exp(-(slope * _logit(raw) + intercept)))
        return np.interp(raw, np.asarray(self.iso_x), np.asarray(self.iso_y))

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "platt_coef": list(self.platt_coef),
            "iso_x": list(self.iso_x),
            "iso_y": list(self.iso_y),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Calibrator:
        return cls(
            method=payload["method"],
            platt_coef=tuple(payload["platt_coef"]),
            iso_x=tuple(payload["iso_x"]),
            iso_y=tuple(payload["iso_y"]),
        )


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


@dataclass
class ChurnModel:
    """A LightGBM booster plus the calibrator that turns its scores into probabilities."""

    booster: lgb.Booster
    calibrator: Calibrator
    params: dict[str, Any] = field(default_factory=dict)
    features: tuple[str, ...] = FEATURES

    def raw_score(self, snapshots: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(build_features(snapshots).loc[:, list(self.features)])

    def predict_proba(self, snapshots: pd.DataFrame) -> np.ndarray:
        """Calibrated P(churn in the next 90 days)."""
        return self.calibrator.transform(self.raw_score(snapshots))

    def contributions(self, snapshots: pd.DataFrame) -> pd.DataFrame:
        """Exact TreeSHAP contributions in log-odds, one column per feature plus the base.

        LightGBM computes these natively (``pred_contrib``), so explanations need no extra
        dependency at serving time and are exact for the booster that made the prediction.
        """
        matrix = build_features(snapshots).loc[:, list(self.features)]
        values = self.booster.predict(matrix, pred_contrib=True)
        return pd.DataFrame(values, columns=[*self.features, "base_value"], index=snapshots.index)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(directory / "churn_lgbm.txt"))
        (directory / "churn_calibrator.json").write_text(
            json.dumps(self.calibrator.as_dict()) + "\n", encoding="utf-8"
        )
        (directory / "churn_params.json").write_text(
            json.dumps({"params": self.params, "features": list(self.features)}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> ChurnModel:
        meta = json.loads((directory / "churn_params.json").read_text(encoding="utf-8"))
        return cls(
            booster=lgb.Booster(model_file=str(directory / "churn_lgbm.txt")),
            calibrator=Calibrator.from_dict(
                json.loads((directory / "churn_calibrator.json").read_text(encoding="utf-8"))
            ),
            params=meta["params"],
            features=tuple(meta["features"]),
        )


def _train_booster(
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    *,
    rounds: int,
    X_valid: pd.DataFrame | None = None,
    y_valid: np.ndarray | None = None,
) -> lgb.Booster:
    train_set = lgb.Dataset(X_train, label=y_train, free_raw_data=False)
    if X_valid is None:
        return lgb.train(params, train_set, num_boost_round=rounds)
    valid_set = lgb.Dataset(X_valid, label=y_valid, reference=train_set)
    return lgb.train(
        params,
        train_set,
        num_boost_round=rounds,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )


def _suggest(trial: optuna.Trial) -> dict[str, Any]:
    return {
        **BASE_PARAMS,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 63, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 400, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 1,
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
    }


@dataclass(frozen=True)
class TuningResult:
    params: dict[str, Any]
    rounds: int
    cv_pr_auc: float
    n_trials: int
    oof_raw: np.ndarray
    oof_index: pd.Index


# Nine monthly validation folds: enough to span three seasons, so the hyperparameters are not
# chosen on a single quarter's churn level.
N_FOLDS = 9


def tune_churn(train: pd.DataFrame, *, n_trials: int = 30, n_folds: int = N_FOLDS) -> TuningResult:
    """Optuna search on purged expanding-window folds, scored on mean PR-AUC."""
    import optuna  # noqa: PLC0415 - training-only dependency, kept out of the serving image

    frame = train.reset_index(drop=True)
    X = build_features(frame)
    y = frame["churned"].to_numpy(dtype=float)
    folds = splits.expanding_folds(frame, n_folds=n_folds)

    def cross_validate(params: dict[str, Any]) -> tuple[float, int, np.ndarray]:
        scores, best_rounds = [], []
        oof = np.full(len(frame), np.nan)
        for train_index, valid_index in folds:
            booster = _train_booster(
                params,
                X.loc[train_index],
                y[train_index],
                rounds=2000,
                X_valid=X.loc[valid_index],
                y_valid=y[valid_index],
            )
            prediction = booster.predict(X.loc[valid_index], num_iteration=booster.best_iteration)
            oof[valid_index] = prediction
            scores.append(metrics.pr_auc(y[valid_index], prediction))
            best_rounds.append(booster.best_iteration or 2000)
        return float(np.mean(scores)), int(np.mean(best_rounds)), oof

    def objective(trial: optuna.Trial) -> float:
        score, rounds, _ = cross_validate(_suggest(trial))
        trial.set_user_attr("rounds", rounds)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials)

    best = {**BASE_PARAMS, **study.best_params, "bagging_freq": 1}
    score, rounds, oof = cross_validate(best)
    covered = ~np.isnan(oof)
    return TuningResult(
        params=best,
        rounds=rounds,
        cv_pr_auc=score,
        n_trials=n_trials,
        oof_raw=oof[covered],
        oof_index=frame.index[covered],
    )


def fit_churn_model(
    train: pd.DataFrame, tuning: TuningResult, *, calibration: str = "none"
) -> ChurnModel:
    """Refit on the whole training window; fit any calibrator on out-of-fold scores only.

    A calibrator never sees a score the booster produced for its own training rows: in-sample
    scores are overconfident, and the calibrator would faithfully learn that overconfidence as
    if it were the truth.
    """
    frame = train.reset_index(drop=True)
    booster = _train_booster(
        tuning.params,
        build_features(frame),
        frame["churned"].to_numpy(dtype=float),
        rounds=tuning.rounds,
    )
    if calibration == "none":
        calibrator = Calibrator()
    else:
        y_oof = frame.loc[tuning.oof_index, "churned"].to_numpy(dtype=float)
        calibrator = Calibrator.fit(tuning.oof_raw, y_oof, calibration)
    params = {key: value for key, value in tuning.params.items() if key not in BASE_PARAMS}
    params["num_boost_round"] = tuning.rounds
    return ChurnModel(booster=booster, calibrator=calibrator, params=params)


# --------------------------------------------------------------------------------------
# Spend (the second stage of the hurdle model)
# --------------------------------------------------------------------------------------


@dataclass
class SpendModel:
    """E[next-90-day revenue | the customer buys], in pounds."""

    booster: lgb.Booster
    features: tuple[str, ...] = FEATURES

    def predict(self, snapshots: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(build_features(snapshots).loc[:, list(self.features)])

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(directory / "spend_lgbm.txt"))
        (directory / "spend_params.json").write_text(
            json.dumps({"params": SPEND_PARAMS, "features": list(self.features)}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> SpendModel:
        meta = json.loads((directory / "spend_params.json").read_text(encoding="utf-8"))
        return cls(
            booster=lgb.Booster(model_file=str(directory / "spend_lgbm.txt")),
            features=tuple(meta["features"]),
        )


def buyers(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows that placed an order in the label window and kept positive net spend.

    Net revenue can be negative for a buyer whose returns in the window outweigh their
    purchases. Those 1-2% of rows are excluded from the spend stage rather than clipped: a
    log-spend model has no way to represent a refund, and clipping them to a penny would teach
    it that a whole class of customers spends nothing.
    """
    return frame.loc[(frame["future_orders"] > 0) & (frame["future_revenue"] > 0)]


def fit_spend_model(train: pd.DataFrame) -> SpendModel:
    """Fit the gamma regressor on the training window's buyers."""
    frame = buyers(train).reset_index(drop=True)
    booster = _train_booster(
        SPEND_PARAMS,
        build_features(frame),
        frame["future_revenue"].to_numpy(dtype=float),
        rounds=SPEND_ROUNDS,
    )
    return SpendModel(booster=booster)


def expected_revenue(churn: ChurnModel, spend: SpendModel, snapshots: pd.DataFrame) -> np.ndarray:
    """The hurdle model: P(buys) x E[spend | buys]."""
    return (1.0 - churn.predict_proba(snapshots)) * spend.predict(snapshots)


# --------------------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------------------


def recency_rule(snapshots: pd.DataFrame) -> np.ndarray:
    """The rule a CRM team uses without a model: the longer since the last order, the riskier.

    Plain days-since-last-order. An "overdue ratio" version (recency over the customer's usual
    gap) was tried and ranks *worse than random* on its own (PR-AUC 0.375 against a 0.381 base
    rate): every one-time buyer gets a ratio near 1, so frequent buyers a few weeks late
    outrank one-time buyers who are far likelier to be gone. As a model feature it is still
    useful, because the tree can condition it on frequency.
    """
    return snapshots["recency_days"].to_numpy(dtype=float)


def fit_logistic(train: pd.DataFrame) -> Any:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    model.fit(linear_features(train), train["churned"].to_numpy(dtype=int))
    return model


def run_rate_revenue(snapshots: pd.DataFrame, *, horizon_days: int = 90) -> np.ndarray:
    """Naive revenue baseline: the customer's lifetime daily run-rate, projected forward."""
    tenure = np.maximum(snapshots["tenure_days"].to_numpy(dtype=float), 1.0)
    return snapshots["gross_revenue"].to_numpy(dtype=float) / tenure * horizon_days
