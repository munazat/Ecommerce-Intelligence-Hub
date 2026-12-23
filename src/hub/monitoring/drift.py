"""Data, prediction and performance drift: what to watch once the model is live.

Three questions, in the order they become answerable:

1. **Has the input data moved?** (available immediately) -- per-feature Population Stability
   Index and a two-sample Kolmogorov-Smirnov test between a reference window and the current
   window. PSI is the industry's working tool -- <0.10 stable, 0.10-0.25 moderate, >0.25 major
   shift -- and is reported with KS because PSI depends on the binning and KS does not.
2. **Have the predictions moved?** (available immediately) -- the same statistics on the churn
   score itself, plus the change in mean predicted churn. Prediction drift without data drift
   points at the model; data drift without prediction drift often means the shift is in
   features the model does not lean on.
3. **Has performance moved?** (available 90 days late) -- PR-AUC and calibration per snapshot
   once labels mature. This is the only one that proves harm, and the only one that arrives
   too late to prevent it, which is why 1 and 2 exist.

The retraining policy these numbers feed is in ``docs/monitoring.md``.

Implemented directly rather than through Evidently: the statistics are short, and owning them
keeps the serving image free of a dependency tree that pins older pandas. The HTML report is
self-contained (inline SVG, no JavaScript) so it can be attached to an email or a ticket.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_MODERATE = 0.10
PSI_MAJOR = 0.25
N_BINS = 10


def psi(reference: np.ndarray, current: np.ndarray, *, bins: int = N_BINS) -> float:
    """Population Stability Index on reference-quantile bins.

    Bins are cut on the *reference* distribution's quantiles, so each holds ~10% of reference
    rows and the index measures how far the current window has moved from that. Empty bins are
    floored at a small probability rather than dropped -- a bin that empties out entirely is the
    strongest drift signal there is, not a numerical nuisance.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        return 0.0 if np.allclose(cur, ref[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(ref, edges)[0] / ref.size
    cur_share = np.histogram(cur, edges)[0] / cur.size
    floor = 1e-4
    ref_share, cur_share = np.maximum(ref_share, floor), np.maximum(cur_share, floor)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def severity(value: float) -> str:
    if not np.isfinite(value):
        return "unknown"
    if value >= PSI_MAJOR:
        return "major"
    if value >= PSI_MODERATE:
        return "moderate"
    return "stable"


def feature_drift(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str] | tuple[str, ...]
) -> pd.DataFrame:
    rows = []
    for feature in features:
        ref = reference[feature].to_numpy(dtype=float)
        cur = current[feature].to_numpy(dtype=float)
        ref_f, cur_f = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
        ks = ks_2samp(ref_f, cur_f) if ref_f.size and cur_f.size else None
        value = psi(ref, cur)
        rows.append(
            {
                "feature": feature,
                "psi": value,
                "severity": severity(value),
                "ks_statistic": float(ks.statistic) if ks else float("nan"),
                "ks_p_value": float(ks.pvalue) if ks else float("nan"),
                "reference_median": float(np.median(ref_f)) if ref_f.size else float("nan"),
                "current_median": float(np.median(cur_f)) if cur_f.size else float("nan"),
                "reference_missing": float(np.mean(~np.isfinite(ref))),
                "current_missing": float(np.mean(~np.isfinite(cur))),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


@dataclass(frozen=True)
class DriftReport:
    reference_label: str
    current_label: str
    features: pd.DataFrame
    prediction: dict[str, float | str]
    performance: pd.DataFrame | None

    @property
    def major_features(self) -> list[str]:
        return self.features.loc[self.features["severity"] == "major", "feature"].tolist()

    @property
    def retrain_recommended(self) -> bool:
        """The policy from docs/monitoring.md, applied mechanically.

        Retrain when the prediction distribution itself shifts majorly, or when three or more
        inputs do: one drifting feature is usually a business change worth a look; several at
        once mean the population the model learned from is gone.
        """
        return self.prediction["severity"] == "major" or len(self.major_features) >= 3


def build_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str] | tuple[str, ...],
    *,
    score_column: str = "p_churn",
    reference_label: str = "reference",
    current_label: str = "current",
    performance: pd.DataFrame | None = None,
) -> DriftReport:
    table = feature_drift(reference, current, features)
    ref_score = reference[score_column].to_numpy(dtype=float)
    cur_score = current[score_column].to_numpy(dtype=float)
    value = psi(ref_score, cur_score)
    prediction = {
        "psi": value,
        "severity": severity(value),
        "ks_statistic": float(ks_2samp(ref_score, cur_score).statistic),
        "reference_mean": float(ref_score.mean()),
        "current_mean": float(cur_score.mean()),
    }
    return DriftReport(reference_label, current_label, table, prediction, performance)


# --------------------------------------------------------------------------------------
# HTML rendering
# --------------------------------------------------------------------------------------

_COLOURS = {"stable": "#2f7d4f", "moderate": "#b7791f", "major": "#b83232", "unknown": "#666"}


def _bar(value: float, scale: float = 0.5, width: int = 160) -> str:
    filled = 0 if not np.isfinite(value) else int(min(value / scale, 1.0) * width)
    colour = _COLOURS[severity(value)]
    return (
        f'<svg width="{width}" height="10" role="img" aria-label="PSI {value:.3f}">'
        f'<rect width="{width}" height="10" fill="#eee"/>'
        f'<rect width="{filled}" height="10" fill="{colour}"/>'
        f'<line x1="{int(PSI_MODERATE / scale * width)}" x2="{int(PSI_MODERATE / scale * width)}" '
        f'y1="0" y2="10" stroke="#999"/>'
        f'<line x1="{int(PSI_MAJOR / scale * width)}" x2="{int(PSI_MAJOR / scale * width)}" '
        f'y1="0" y2="10" stroke="#555"/></svg>'
    )


def render_html(report: DriftReport, *, title: str = "Model monitoring report") -> str:
    def esc(value: object) -> str:
        return html.escape(str(value))

    rows = "\n".join(
        f"<tr><td>{esc(r.feature)}</td><td>{r.psi:.3f}</td><td>{_bar(r.psi)}</td>"
        f'<td style="color:{_COLOURS[r.severity]};font-weight:600">{esc(r.severity)}</td>'
        f"<td>{r.ks_statistic:.3f}</td><td>{r.reference_median:,.2f}</td>"
        f"<td>{r.current_median:,.2f}</td></tr>"
        for r in report.features.itertuples()
    )
    prediction = report.prediction
    performance = ""
    if report.performance is not None and not report.performance.empty:
        perf_rows = "\n".join(
            "<tr>" + "".join(f"<td>{esc(_fmt(value))}</td>" for value in row) + "</tr>"
            for row in report.performance.itertuples(index=False)
        )
        headers = "".join(f"<th>{esc(column)}</th>" for column in report.performance.columns)
        performance = (
            "<h2>3. Performance once labels mature</h2>"
            f"<table><thead><tr>{headers}</tr></thead><tbody>{perf_rows}</tbody></table>"
        )
    verdict = (
        '<p class="alert">Retraining recommended under the monitoring policy.</p>'
        if report.retrain_recommended
        else '<p class="ok">No retraining trigger fired.</p>'
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:980px;margin:32px auto;
padding:0 16px;color:#1d2330}}
table{{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0 28px}}
th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid #e5e7eb}}
th{{background:#f6f7f9}} .alert{{background:#fdecec;border-left:4px solid #b83232;padding:10px}}
.ok{{background:#eaf6ee;border-left:4px solid #2f7d4f;padding:10px}} small{{color:#667}}
</style></head><body>
<h1>{esc(title)}</h1>
<p><strong>Reference:</strong> {esc(report.reference_label)} &nbsp;·&nbsp;
<strong>Current:</strong> {esc(report.current_label)}</p>
{verdict}
<h2>1. Input drift</h2>
<small>PSI on reference deciles: &lt;0.10 stable, 0.10-0.25 moderate, &gt;0.25 major.</small>
<table><thead><tr><th>Feature</th><th>PSI</th><th></th><th>Severity</th><th>KS</th>
<th>Ref. median</th><th>Current median</th></tr></thead><tbody>{rows}</tbody></table>
<h2>2. Prediction drift</h2>
<table><tbody>
<tr><td>PSI of churn score</td><td>{prediction["psi"]:.3f} ({esc(prediction["severity"])})</td></tr>
<tr><td>KS statistic</td><td>{prediction["ks_statistic"]:.3f}</td></tr>
<tr><td>Mean predicted churn</td><td>{prediction["reference_mean"]:.1%} &rarr;
{prediction["current_mean"]:.1%}</td></tr>
</tbody></table>
{performance}
<small>Generated by hub.monitoring.drift. Policy: docs/monitoring.md.</small>
</body></html>
"""


def _fmt(value: object) -> str:
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
