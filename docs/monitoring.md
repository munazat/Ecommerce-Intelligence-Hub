# Monitoring and retraining policy

What is watched once the churn and CLV models are serving, what each signal means, and what
happens when one fires. The numbers are produced by `uv run python -m hub.monitoring.report`,
which writes [`reports/monitoring.html`](../reports/monitoring.html) and
`reports/monitoring.json`.

## Three signals, three delays

| Signal | Available | What it proves | Statistic |
|---|---|---|---|
| Input drift | immediately | the population has changed | PSI on reference deciles + KS, per feature |
| Prediction drift | immediately | the model's view of the population has changed | PSI + KS on the churn score, change in mean |
| Performance drift | 90 days late | the model has got worse | PR-AUC, Brier and calibration gap per snapshot |

Only performance drift proves harm, and it arrives a full label window after the harm began.
Input and prediction drift are the early warning; they justify a look, not automatically a
retrain.

PSI thresholds follow common credit-risk practice: below 0.10 stable, 0.10 to 0.25 moderate,
above 0.25 major.

## Retraining triggers

Retrain (rerun `uv run python -m hub.models.train`) when **any** of these hold:

1. **Prediction drift is major**: churn-score PSI above 0.25.
2. **Broad input drift**: three or more features with PSI above 0.25 at once.
3. **Performance decay**: PR-AUC on the latest matured snapshot falls below the BG/NBD
   baseline on the same snapshot, or the calibration gap (realised minus mean predicted churn)
   exceeds 8 percentage points for two consecutive snapshots.
4. **Scheduled**: every quarter regardless, so each retrain adds the newest season of labels.

Triggers 1 and 2 are applied mechanically by `DriftReport.retrain_recommended`. Trigger 3
needs matured labels and is read from the per-snapshot table at the bottom of the report.

A retrain is promoted only if, on the new held-out window, it is no worse than the current
model on PR-AUC (paired bootstrap interval on the difference includes or exceeds zero) and on
Brier score. Otherwise the current model stays and the drift is investigated as a data issue.

## The current report, read

Reference: the 2011-06-01 evaluation boundary. Current: the 2011-12-01 scoring date.

- **Churn score PSI 0.148 (moderate).** Mean predicted churn moves from 53.5% to 56.6%. That is
  the expected direction for a December snapshot, whose 90-day window covers the post-Christmas
  quiet season, and it matches the seasonal swing in realised churn (31% to 58% across
  snapshots).
- **Two major input shifts: `tenure_days` (PSI 0.95) and `recency_days` (0.32).** This is the
  customer base ageing by six months, not a change in behaviour. Every customer's tenure grows
  by 183 days between the two windows, and recency grows for everyone who did not buy in
  between.
- **Rhythm-relative features are stable**: overdue ratio (0.07), orders per month (0.07),
  average gap between orders (0.04). This is the design argument for them: features expressed
  relative to a customer's own history survive the passage of time, while raw durations drift
  by construction.
- **No trigger fires.** Two major features is below the three-feature rule, and the score
  shift is moderate.

## What would be done in production

- Run the monitoring report on every scoring run and attach the HTML to the run's ticket.
- Alert on triggers 1 and 2; review trigger 3 monthly once labels mature.
- Treat a drift in `return_rate` or `monetary` without a matching business event (pricing,
  returns-policy or catalogue change) as a data-pipeline incident first: in this warehouse
  those columns depend on the cancellation and adjustment flags in the silver layer, and a
  change in upstream invoice conventions would show up there before anywhere else.
