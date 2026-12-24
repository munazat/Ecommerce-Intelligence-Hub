# Model card

The models behind every score in the dashboard, API and briefs. Numbers come from
`reports/models.json`, written by `uv run python -m hub.models.train`.

## Intended use

- **Ranking customers by risk of lapsing** in the next 90 days, so a retention budget goes to
  the people most likely to need it.
- **Estimating 90-day revenue per customer** for budget sizing and for the expected-profit
  targeting rule.
- **Not** for decisions about individuals with legal or similarly significant effects (credit,
  pricing discrimination, employment). The scores describe buying behaviour only.
- **Not** a causal estimate. A high churn score says a customer is likely to lapse, not that
  contacting them will change that. The effect of a contact can only be measured by holding
  back a random group from a campaign list and comparing.

## Models

| Output | Model | Shipped artefact |
|---|---|---|
| P(no order in 90 days), active customers | LightGBM binary classifier, 94 rounds, tuned with Optuna (40 trials, 9 purged expanding-window folds) | `artifacts/models/churn_lgbm.txt` |
| P(no order in 90 days), lapsed customers (silent over 90 days) | BG/NBD probability of no purchase in the next 90 days | `artifacts/models/probabilistic.json` |
| Expected spend if the customer buys | LightGBM regressor, gamma objective, trained on buyers only, scaled by the share of past orders the customer kept (net over gross revenue) | `artifacts/models/spend_lgbm.txt` |
| Expected 90-day revenue | (1 - P(churn)) x expected spend: a hurdle model. For an uploaded store: that store's own BG/NBD x Gamma-Gamma, scaled the same way | computed |
| P(alive), expected orders, CLV | BG/NBD and Gamma-Gamma, maximum likelihood (SciPy) | `artifacts/models/probabilistic.json` |
| Segment | Nearest K-Means centroid on scaled RFM-style features | `artifacts/models/segments.json` |
| Products to offer | Item-item cosine similarity on the customer x product purchase matrix; owned products excluded | `artifacts/recommendations.parquet` |
| Reasons for a score | TreeSHAP contributions from LightGBM (`pred_contrib`) | computed |

All artefacts are text or JSON: no pickles, so the bundle is diffable, portable across
library versions and safe to load.

## Data

- **Source:** Online Retail II (UCI, CC BY 4.0). One UK online wholesaler of giftware and
  homewares, December 2009 to December 2011.
- **Unit:** one customer at one monthly snapshot date. Features use only orders strictly before
  the snapshot; the label uses only the 90 days on or after it.
- **Training:** 14 snapshots (February 2010 to March 2011), 28,727 rows, with every snapshot
  whose label window would overlap the test period removed.
- **Test:** 4 snapshots (June to September 2011), 7,876 rows, churn base rate 38.1%.
- **Production fit:** the shipped models are refitted on all labelled snapshots (40,270 rows)
  and score the 5,853 customers with at least one purchase before 1 December 2011: 2,841
  active (a purchase in the previous 90 days) and 3,012 lapsed.

### Features

Recency, tenure, frequency, invoice count, average order value, line count, distinct
products, active days, units, net and gross revenue, return rate, average days between
orders, plus derived features: how overdue the next order is against the customer's own
rhythm, orders and revenue per month of tenure, lines per order, a single-purchase flag and
the calendar month. Definitions: [`metrics_dictionary.md`](metrics_dictionary.md) and
`src/hub/features/engineering.py`.

## Performance

Held-out months, with 95% paired-bootstrap intervals for differences.

| Model | PR-AUC | ROC-AUC | Lift, top decile | Brier |
|---|---|---|---|---|
| Recency rule | 0.469 | 0.603 | 1.36 | n/a |
| Logistic regression | 0.636 | 0.763 | 1.91 | 0.201 |
| BG/NBD | 0.639 | 0.762 | 1.93 | 0.190 |
| LightGBM | 0.639 | 0.768 | 1.96 | 0.191 |

- LightGBM vs BG/NBD: +0.001 PR-AUC (−0.012 to +0.013). A tie.
- LightGBM vs recency rule: +0.170 (+0.151 to +0.188). A clear win.
- Logistic regression is ahead of LightGBM by 0.011-0.022 PR-AUC in each of the four test
  months; only the pooled figure favours LightGBM. LightGBM ships for its per-customer
  explanations, not for accuracy.

### Lapsed customers

The churn model trains only on customers with a purchase in the 90 days before a snapshot.
On the same held-out months, among customers silent longer:

| Silence | Customers | Observed churn | LightGBM | BG/NBD |
|---|---|---|---|---|
| 91-180 days | 3,052 | 64.6% | 49.6% | 63.6% |
| 181-365 days | 6,359 | 79.9% | 56.1% | 80.2% |
| Over 365 days | 2,951 | 92.5% | 63.3% | 90.6% |
| All lapsed (Brier) | 12,498 | | 0.204 | 0.149 |

BG/NBD scores lapsed customers in production. It cannot estimate P(alive) for a one-time
buyer (it reports 100% by construction), so that number is not shown for them.

### A second retailer

`uv run python -m hub.evaluation.transfer` runs CDNOW, an online music retailer (USD,
1997-1998), through the upload path at four dates. Predicted 90-day revenue from the store's
own refitted BG/NBD x Gamma-Gamma was 0.77-1.11x actual; the reference spend model applied
directly was 1.65-3.82x, which is why client values no longer use it. Active-customer churn
ranking: ROC-AUC 0.69-0.72 against 0.58-0.61 for a recency rule
([`reports/transfer_cdnow.json`](../reports/transfer_cdnow.json)).

### Recommendations

Fitted on purchases before 1 September 2011, scored on products each customer bought for the
first time in the next 90 days. Only the 2,108 customers with history who bought at least one
modelled product new to them are counted, so the hit rate is conditional on a new purchase
happening:

| Model | Hit rate at 5 | Precision at 5 |
|---|---|---|
| Most popular products not yet owned | 19.9% | 4.8% |
| Item-item co-purchase (shipped) | 25.1% | 7.0% |

### Calibration

Three options were measured on the held-out months:

| Calibration | Brier | Mean predicted | Observed rate |
|---|---|---|---|
| None (shipped) | 0.191 | 36.4% | 38.1% |
| Platt, fitted out of fold | 0.198 | 48.3% | 38.1% |
| Isotonic, fitted out of fold | 0.202 | 47.6% | 38.1% |

Both calibrators learned the higher churn rate of the training period and overshot a
lower-churn test period. The raw model was better calibrated and ships uncalibrated.

## Known limitations

- **Seasonal base rate.** Churn varies from 31% to 58% by snapshot month. The calendar month is
  a feature, but probabilities in an unusual season deserve less trust than the ranking.
- **Wholesale-heavy population.** Purchase rhythms are longer than a typical consumer store.
  When the model scores another business (bring-your-own-data), it warns if that store's median
  gap between orders is outside half to double the reference's 74 days. Order values are
  rescaled to the reference median before the transferred model sees them, so a store's
  currency does not move its scores.
- **Cancellations inside the features.** The churn and spend models were trained on gross
  order values, which count orders later cancelled. Values are corrected afterwards by the
  share each customer kept; the features themselves are unchanged.
- **Customers without an id** (22.8% of rows) cannot be scored; their revenue is in the
  forecast but not in customer-level numbers.
- **Proportional hazards fail** for the survival analysis (three covariates violate the
  assumption); the survival results are used descriptively, not for scoring.

## Monitoring and retraining

Each scoring run compares feature and score distributions with the evaluation snapshot (PSI
and KS). Retraining is triggered by a major shift in the score distribution or a fall in
labelled performance once outcomes arrive, not by drift in features that age by construction
(tenure, recency). Policy: [`monitoring.md`](monitoring.md).

## Fairness and privacy

No protected attributes are used or available. Country is not a model feature; it is used
only for filtering and reporting. Client uploads in the dashboard are processed in memory and
never written to disk; the last few results are cached in the server's memory until it
restarts. Customer identifiers can be replaced with codes before upload without affecting
results.
