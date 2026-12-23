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
  contacting them will change that. The effect of a contact is measured by the randomised
  holdout built into each campaign list.

## Models

| Output | Model | Shipped artefact |
|---|---|---|
| P(no order in 90 days) | LightGBM binary classifier, 94 rounds, tuned with Optuna (40 trials, 9 purged expanding-window folds) | `artifacts/models/churn_lgbm.txt` |
| Expected spend if the customer buys | LightGBM regressor, gamma objective, trained on buyers only | `artifacts/models/spend_lgbm.txt` |
| Expected 90-day revenue | (1 - P(churn)) x expected spend: a hurdle model | computed |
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
  and score the 5,853 customers active by 1 December 2011.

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

### Recommendations

Fitted on purchases before 1 September 2011, scored on products each customer bought for the
first time in the next 90 days (customers with history who tried at least one modelled
product):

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
  gap between orders is outside half to double the reference's 74 days.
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
not stored; customer identifiers can be hashed before upload without affecting results.
