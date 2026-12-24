# Design decisions

Short records of the choices that shape the system, what was rejected and why. Each one is
worth revisiting if its reason stops being true.

## 1. Point-in-time snapshots instead of a single customer table

**Decision.** Build features per customer per monthly snapshot, from history strictly before
the snapshot, with labels from the 90 days after it.
**Why.** A single "current" customer table leaks the future into training the moment a label
is attached. Snapshots also multiply training rows across seasons.
**Rejected.** Random train/test split of customers: it mixes time periods and overstates
accuracy.

## 2. Purge training snapshots whose label window overlaps the test period

**Decision.** Drop any training snapshot whose 90-day label window ends after the test
boundary; cross-validation folds are purged the same way.
**Why.** Without purging, the last training months see the outcomes of the first test months.
**Cost.** Fewer training rows near the boundary, accepted.

## 3. BG/NBD and Gamma-Gamma written by hand

**Decision.** Implement the likelihoods and closed-form expectations directly with SciPy.
**Why.** The likelihoods are short, and a tested implementation (parameter recovery on
simulated data) keeps the dependency footprint small and the maths reviewable. It also gives
the closed-form P(no purchase in t days) that the churn comparison needs.

## 4. Ship LightGBM even though it ties BG/NBD

**Decision.** LightGBM is the production churn model; BG/NBD stays as the benchmark and powers
P(alive) and lifetime value.
**Why.** Accuracy is equal, but LightGBM gives per-customer reasons (TreeSHAP), uses
features BG/NBD cannot (returns, product breadth, seasonality) and transfers to new stores
without refitting. The tie is published, not hidden.

## 5. No probability calibrator

**Decision.** Ship raw LightGBM probabilities.
**Why.** Platt and isotonic calibration, fitted out of fold, both made the Brier score worse
on the held-out months by carrying the training period's higher churn rate forward. See the
model card.

## 6. Hurdle model with a gamma objective for spend

**Decision.** P(buys) x expected spend if buying, with the spend model trained on buyers using
a gamma objective.
**Why.** A log-target regression needed a retransformation (smearing) factor of 0.61, a sign
that back-transformed predictions were badly biased; the gamma objective models positive,
skewed spend on its own scale.

## 7. Forecasting: closure-adjusted harmonic regression chosen by a fixed rule

**Decision.** Compare four models on nine rolling origins and pick the lowest MASE among
models whose 80% interval covers at least 70% of outcomes.
**Why.** A rule written before the comparison prevents picking a model for its story. Christmas
closure weeks are interpolated before fitting and the closure factor is re-applied, because a
near-zero week breaks log-scale models.
**Not evaluated.** Prophet (a heavy dependency whose main strengths, holidays and seasonality,
the harmonic model already covers explicitly) and gradient boosting on lags (two years of
history means only two Christmases to learn from).

## 8. Expected profit, not churn probability, decides who is contacted

**Decision.** Contact a customer when the margin from saving them exceeds the vouchers given to
customers who would have bought anyway plus the contact cost.
**Why.** "High risk" includes small accounts not worth a contact and loyal accounts who redeem
vouchers they did not need. On the reference data, contacting everyone loses £31k and the
expected-profit rule makes £7.1k, if the assumed save rates hold.
**Caveat.** The save rate is an assumption until a randomised holdout measures it; every list
ships with experiment sizing.

## 9. Drift monitoring written in-house

**Decision.** PSI and KS checks rendered to a self-contained HTML report.
**Why.** The checks needed are small and well defined. A monitoring framework would add a
large dependency tree to the serving image for two statistics.

## 10. JSON and text artefacts, never pickles

**Decision.** Models are saved as LightGBM text dumps and JSON parameters.
**Why.** Pickles execute code on load, break across library versions and cannot be reviewed in
a pull request.

## 11. One model bundle, many surfaces

**Decision.** The API, dashboard, PDF briefs and onboarding all load the same `ScoringBundle`.
**Why.** A number shown in the dashboard must match the brief and the API. Tests assert that
the online feature code reproduces the SQL features exactly.

## 12. Transfer the churn model to new stores; refit the value models

**Decision.** For a client upload, BG/NBD and Gamma-Gamma are refitted on the client's data;
the LightGBM churn model is transferred from the reference retailer.
**Why.** A probabilistic model refits in seconds on a few hundred customers; a tuned
classifier needs labelled history the client may not have yet. The brief states this and warns
when the client's purchase rhythm differs from the reference.

## 13. Dashboard reads compact aggregates, not the warehouse

**Decision.** `hub.dashboard.artifacts` precomputes about 1.5 MB of monthly, cohort, product and
order-timeline tables that are committed.
**Why.** The app must open from a fresh clone, on a free hosting tier and inside the Docker
image, in seconds, without the 1M-row warehouse.

## 14. Training-only dependencies are an extra

**Decision.** Optuna, MLflow, lifelines and the Kaggle client live in the `train` extra.
**Why.** The serving image installs only what scoring, the API and the dashboard need.

## 15. Every contact list carries its own hold-out group

**Decision.** Lists from the upload page, the campaign optimizer and `make decision` are split
at random into `contact` and `hold out`, stratified by active and lapsed customers, with the
seed written into the file as `test_id`. The **Read my result** page compares the two groups in
a later export: extra orders, revenue and profit, with a 95% interval, and the test size needed
when the interval still covers zero.
**Why.** The save rate drives every profit figure and nothing in past orders can measure it.
A hold-out made at the moment the list is made is the cheapest way to replace the assumption
with a measurement, and keeping the seed in the file means the split can be checked later.

## 16. The Discount Leak Check describes; it does not claim causation

**Decision.** Discounted orders are grouped by what came before them (first order, customer
already buying within 90 days, customer coming back), overall and by code. The page and the
brief say this shows where discounts went, not what they caused, and point to a hold-out test.
**Why.** A discounted order from a regular full-price buyer is a likely leak, but only a
randomised comparison proves it. Order-level discounts are taken off revenue once: the larger
of the order's Discount Amount and the sum of its line discounts.
