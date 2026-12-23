"""Model health: how good the models are, against what, and whether they still hold."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hubui import data, theme

theme.header(
    "Model health",
    "Can these numbers be trusted?",
    "Every model is scored on months it never saw and compared with simpler alternatives. "
    "Drift is checked before each scoring run.",
)

models = data.report("models")
monitoring = data.report("monitoring")
split = models["split"]
production = models["production"]

comparison = pd.DataFrame(models["churn"]["comparison"])
best = comparison.set_index("model").loc["LightGBM"]
recency = comparison.set_index("model").loc["Recency rule"]
retrain = "recommended" if monitoring["retrain_recommended"] else "not needed"
status = "major" if monitoring["retrain_recommended"] else monitoring["prediction"]["severity"]

theme.kpi_row(
    [
        theme.kpi("Churn PR-AUC", f"{best['pr_auc']:.3f}",
                  f"base rate {split['test_base_rate']:.1%}; recency rule {recency['pr_auc']:.3f}"),
        theme.kpi("Lift in top decile", f"{best['lift_top_decile']:.2f}x", "vs random targeting"),
        theme.kpi("Brier score", f"{best['brier']:.3f}", "lower is better"),
        theme.kpi("Score drift (PSI)", f"{monitoring['prediction']['psi']:.3f}",
                  f"{status}; retrain {retrain}"),
    ]
)  # fmt: skip
theme.callout(
    f"Trained on {split['n_train_snapshots']} monthly snapshots and tested on "
    f"{len(split['test_snapshots'])} later months ({split['test_rows']:,} customer-months). "
    "Training snapshots whose 90-day label window overlaps the test period were purged, so the "
    "test score is not flattered by leakage."
)

tab_churn, tab_value, tab_drift = st.tabs(["Churn model", "Revenue model", "Drift"])
with tab_churn:
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure(
            go.Bar(
                y=comparison["model"], x=comparison["pr_auc"], orientation="h",
                marker_color=[theme.ACCENT if m == "LightGBM" else theme.CATEGORICAL[0]
                              for m in comparison["model"]],
                text=comparison["pr_auc"].map("{:.3f}".format), textposition="outside",
                hovertemplate="%{y}: %{x:.3f}<extra></extra>",
            )
        )  # fmt: skip
        fig.add_vline(
            x=split["test_base_rate"],
            line_dash="dot",
            line_color=theme.INK_SECONDARY,
            annotation_text="random ranking",
            annotation_position="top",
        )
        fig.update_layout(
            title="PR-AUC on held-out months (higher is better)",
            height=300,
            hovermode="closest",
            xaxis_range=[0, 0.75],
        )
        st.plotly_chart(fig, width="stretch")  # fmt: skip
    with right:
        boot = pd.DataFrame(models["churn"]["bootstrap"])
        boot = boot.loc[boot["metric"] == "pr_auc"]
        st.markdown("**Paired bootstrap, PR-AUC difference (LightGBM minus rival)**")
        st.dataframe(
            boot[["model_b", "difference", "ci_low", "ci_high", "excludes_zero"]].round(3),
            hide_index=True,
            width="stretch",
            column_config={
                "model_b": "Rival",
                "difference": "Difference",
                "ci_low": "95% CI low",
                "ci_high": "95% CI high",
                "excludes_zero": "Significant",
            },
        )
        st.caption(
            "LightGBM clearly beats the recency rule but ties BG/NBD and logistic regression: "
            "the honest reading is that the signal is mostly recency and frequency."
        )
    a, b = st.columns(2)
    a.image(str(data.FIGURES / "churn_calibration.png"), caption="Calibration on held-out months")
    b.image(str(data.FIGURES / "churn_shap_importance.png"), caption="Global feature importance")

with tab_value:
    revenue = pd.DataFrame(models["revenue"]["comparison"])
    st.dataframe(
        revenue[["model", "mae", "rmse", "bias", "spearman", "captured_top_20pct"]].round(3),
        hide_index=True,
        width="stretch",
        column_config={
            "model": "Model",
            "mae": st.column_config.NumberColumn("MAE (£)", format="localized"),
            "rmse": st.column_config.NumberColumn("RMSE (£)", format="localized"),
            "bias": st.column_config.NumberColumn("Bias (£)", format="localized"),
            "captured_top_20pct": st.column_config.NumberColumn(
                "Revenue captured by top 20%", format="percent"
            ),
        },
    )
    st.image(str(data.FIGURES / "bgnbd_holdout.png"), caption="BG/NBD: predicted vs actual orders")

with tab_drift:
    features = pd.DataFrame(monitoring["features"])
    features["status"] = features["severity"].map(
        {"none": "● stable", "moderate": "▲ moderate", "major": "■ major"}
    )
    st.markdown(
        f"Reference: **{monitoring['reference']}** · Current: **{monitoring['current']}**. "
        "PSI below 0.1 is stable, 0.1-0.25 moderate, above 0.25 major."
    )
    st.dataframe(
        features[["feature", "psi", "status", "ks_statistic", "reference_median",
                  "current_median"]].round(3),
        hide_index=True, width="stretch",
        column_config={"psi": st.column_config.ProgressColumn("PSI", min_value=0, max_value=1,
                                                              format="%.3f")},
    )  # fmt: skip
    st.caption(
        "Tenure and recency drift by construction (the same customers are six months older); "
        "the retraining policy in docs/monitoring.md asks for a retrain only when the score "
        "distribution itself shifts or labelled performance falls."
    )
    st.caption(
        f"Model version {production['package_version']}, trained {production['trained_at']}."
    )
