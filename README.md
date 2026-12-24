<img src="docs/images/card.svg" width="100%" alt="Ecommerce Intelligence Hub: tells an online shop which customers are leaving, and which are worth a message.">

# Ecommerce Intelligence Hub

[![CI](https://github.com/munazat/Ecommerce-Intelligence-Hub/actions/workflows/ci.yml/badge.svg)](https://github.com/munazat/Ecommerce-Intelligence-Hub/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-393-2a9d8f)
![Coverage](https://img.shields.io/badge/coverage-73%25-2a9d8f)

**Customer retention analytics for online retailers.** Upload an order export, confirm the
totals match your shop, and get every customer scored for churn risk and 90-day value, a
contact list that only includes people worth the cost of contacting, the save rate at which
that list breaks even, a check of where past discount codes went, and a two-page brief. Every
list comes with a random hold-out group, and a month later the same app reads what the
campaign really earned. Built on one public retailer and checked on a second real retailer it
never saw.

![Campaign optimizer](docs/images/dashboard_campaign.png)

| | |
|---|---|
| **Sample briefs** | [Reference retailer (PDF)](reports/executive_summary_reference.pdf) · [Sample store in Shopify's export layout (PDF)](reports/executive_summary_sample_client.pdf). Both use the same public 2009-2011 dataset; neither is a client. |
| **Dashboard** | `make dashboard` or `docker compose up`, then open http://localhost:8501 |
| **API** | `make api`, then open http://localhost:8000/docs |
| **Landing page** | [munazat.github.io/Ecommerce-Intelligence-Hub](https://munazat.github.io/Ecommerce-Intelligence-Hub/) (built from [`site/`](site/)) |

---

## What it answers

| Question | How | Result |
|---|---|---|
| Who will stop buying? | LightGBM for customers who bought in the last 90 days; BG/NBD for customers silent longer, whom LightGBM never learned from | PR-AUC 0.639 against 0.469 for a recency rule. Logistic regression and BG/NBD are as good (logistic regression is ahead by 0.01-0.02 in each of the four test months). On lapsed customers BG/NBD predicted 78% churn against 79% observed, where LightGBM said 56%. On a second retailer, ROC-AUC 0.69-0.72 against 0.58-0.61 for the recency rule. |
| What is each customer worth? | Every value net of refunds and cancellations. Reference: hurdle model. Any uploaded store: BG/NBD x Gamma-Gamma refitted on its own orders | Reference MAE £554 (BG/NBD) and £570 (hurdle) against £813 for a run-rate rule. On a second real retailer (CDNOW), predicted 90-day revenue was 0.77-1.11x what happened; the reference spend model would have said 1.65-3.82x. |
| Whom should we contact? | Expected-profit targeting, active and lapsed customers planned separately, profit shown at several save rates with a break-even | 1,907 customers worth contacting for £7.1k expected if 15% of at-risk active and 5% of lapsed customers come back. The list breaks even at 9.8% and 3.1%; contacting everyone loses £31k. |
| What should we offer them? | Item-item co-purchase recommendations, products the customer has not bought yet | Among 2,108 customers who bought a product new to them in the next 90 days, 25.1% bought one of their top 5, against 19.9% for best-sellers |
| Are discounts going to people who would buy anyway? | Discount Leak Check: every discounted order is a first order, a customer already buying (ordered in the last 90 days) or a customer coming back | On the sample store (real orders, simulated codes), 46% of discount value went to customers already buying, most of them full-price buyers before. It shows where discounts went, not what they caused |
| Did the campaign work? | Every contact list is split at random into `contact` and `hold out` (seeded, stratified, the seed saved in the file). **Read my result** compares the groups in a later export | Extra orders, extra revenue and extra profit after margin, discounts and contact costs, with a 95% interval and the test size needed when the answer is not yet clear |
| What will next quarter bring? (reference retailer only) | Four models compared on 9 rolling origins | Harmonic regression has the best weekly shape (9% lower MASE than seasonal naive), but for the quarter total "same weeks last year" was closer (6.7% mean absolute error against 11.8%), and its 80% interval covered 94% of outcomes, so it is too wide |

Reference data: [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
(UCI, CC BY 4.0). A UK online gift and homeware wholesaler: 1,033,036 order lines, 53,628
invoices, 5,942 customers, December 2009 to December 2011.

## Why the numbers can be trusted

- **No leakage, enforced by test.** Features come from a point-in-time snapshot table: each
  row sees only history before its date, labels only the 90 days after it. Training snapshots
  whose label window overlaps the test period are purged. A test inserts a future purchase and
  asserts the features do not move.
- **Every model faces a simple baseline.** Paired bootstrap intervals on every comparison.
  The honest result is reported: LightGBM ties BG/NBD on churn ranking (difference
  0.001, 95% CI −0.012 to 0.013) and both crush the recency rule. Calibration methods that
  made probabilities worse were measured and not shipped.
- **Training and serving share one definition.** The SQL feature pipeline and the online
  Python implementation agree exactly on all 4,998 customers at a test date, and a test keeps
  it that way.
- **Tested on a shop it never saw.** `make transfer` runs a second real retailer (CDNOW, an
  online music shop) through the exact upload path at four dates and checks the brief against
  the following 90 days ([`reports/transfer_cdnow.json`](reports/transfer_cdnow.json)). That
  test found the reference spend model overstating a new store's revenue up to 3.8x; client
  values now come from the store's own refitted models.
- **Real exports, not clean demos.** The upload path is tested on Shopify's actual layout:
  order fields blank on later lines, an order `Total` that is not a line total, refunds on the
  original order, day-first dates, prices written as text, rupees, phone-only customers. The
  owner confirms the totals before any result appears, and the page stops if more than 5% of
  rows cannot be read.
- **Assumptions are visible.** The save rate, margin, voucher and contact cost behind every
  campaign number are on screen and adjustable. The save rate is an assumption until a
  randomised hold-out measures it, so profit is shown at 5%, 10% and 15% with the break-even
  rate, never as one figure, and every list carries the hold-out group that measures it.
- **Drift is watched.** PSI and KS checks against the evaluation snapshot before each
  scoring run, with a written retraining policy ([`docs/monitoring.md`](docs/monitoring.md)).

## The product

| Surface | What it does |
|---|---|
| **Upload page** ([`app/views/upload.py`](app/views/upload.py)) | Analyses a store's own export: data check to confirm, the owner's own margin, voucher and contact cost, profit scenarios with break-even, Discount Leak Check, PDF brief and a contact list with its hold-out group |
| **Read my result** ([`app/views/result.py`](app/views/result.py)) | Upload the contact list and a later export: extra orders, revenue and profit caused by the campaign, with a confidence range. A simulated example shows how it reads |
| **Reference dashboard** ([`app/`](app/)) | The full product on the reference retailer: overview, cohorts, segments, Customer 360 with the reasons for each score, campaign optimizer, forecast, model health |
| **PDF briefs** ([`src/hub/reporting/`](src/hub/reporting/)) | Two pages: KPIs, plain-English findings computed from the data, recommended actions, charts, assumptions and method |
| **REST API** ([`src/hub/api/`](src/hub/api/)) | Scores customers from features or raw order lines. Customer lookup, campaign plan and forecast serve the reference retailer only. Closed until API keys are set; per-key rate limit; no cross-origin access by default |
| **Bring your own data** ([`src/hub/onboarding.py`](src/hub/onboarding.py)) | Shopify, WooCommerce or generic CSV/Excel in any common encoding and delimiter; columns mapped automatically; refunds netted once; value models refitted on the store's own history |

<table>
<tr>
<td><img src="docs/images/dashboard_customer.png" alt="Customer 360"></td>
<td><img src="docs/images/dashboard_forecast.png" alt="Revenue forecast"></td>
</tr>
</table>

<details>
<summary>A 13-second tour of the dashboard pages</summary>

![Dashboard tour: overview, segments, Customer 360, campaign optimizer, forecast](docs/images/tour.gif)

</details>

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Everything the dashboard, API and briefs need is
committed, so none of this needs the dataset.

```bash
uv sync --all-extras --dev      # or: make install
make dashboard                  # http://localhost:8501
make api                        # http://localhost:8000/docs
make brief ORDERS=data/sample/shopify_orders_sample.csv NAME="Sample store"
make check                      # ruff + pytest
```

With Docker:

```bash
docker compose up --build       # API on :8000, dashboard on :8501
```

Windows without `make`: every target in the [`Makefile`](Makefile) is one `uv run` line.

### Rebuilding everything from the source data

```bash
make data        # download, bronze, silver, gold, point-in-time snapshots (~1 min)
make models      # analysis, segmentation, training with Optuna, scoring, forecasting (~10 min)
make reports     # campaign decision, drift report, PDF briefs
make dashboard-data
```

Training logs to a local MLflow store (`mlruns/`, not committed).

## Architecture

```
 Order exports ─┐
 (UCI, Shopify, │   bronze ──► silver ──► gold (DuckDB SQL) ──► customer_snapshots
  WooCommerce)  │   raw        cleaned,    facts and              point-in-time features
                │              contracts   dimensions             and 90-day labels
                │                                                       │
                │      ┌───────────────────────────┬──────────────────┼────────────────┐
                │      ▼                           ▼                  ▼                ▼
                │  segmentation             churn + value         forecasting      drift monitor
                │  (K-Means, profiled)      (LightGBM, BG/NBD,    (4 models,       (PSI, KS)
                │                            hurdle, survival)     backtested)
                │      └──────────────┬────────────┴──────────────────┘
                │                     ▼
                │          scoring bundle (JSON + LightGBM text, no pickles)
                │                     │
                └──► onboarding ──────┼──► decision layer (expected profit, budget, A/B sizing)
                                      │
                  ┌───────────────────┼─────────────────────┐
                  ▼                   ▼                     ▼
             FastAPI service    Streamlit dashboard     PDF briefs
```

| Layer | Stack |
|---|---|
| Storage and transforms | Parquet, DuckDB SQL, pandera contracts |
| Models | LightGBM, hand-written BG/NBD and Gamma-Gamma (SciPy), statsmodels, lifelines, scikit-learn, Optuna |
| Tracking | MLflow (local) |
| Serving | FastAPI, Streamlit, Plotly, ReportLab |
| Delivery | Docker, docker compose, GitHub Actions (lint, 376 tests with a 70% coverage floor, image build and smoke test) |
| Site | Static HTML, three.js |

## Results in detail

**Churn: no order in the next 90 days.** Trained on 14 monthly snapshots, tested on four later
months (7,876 customer-months, base rate 38.1%).

| Model | PR-AUC | ROC-AUC | Lift, top decile | Brier |
|---|---|---|---|---|
| Recency rule | 0.469 | 0.603 | 1.36 | n/a |
| Logistic regression | 0.636 | 0.763 | 1.91 | 0.201 |
| BG/NBD | 0.639 | 0.762 | 1.93 | 0.190 |
| **LightGBM (shipped)** | **0.639** | **0.768** | **1.96** | 0.191 |

LightGBM ships because it explains each score (TreeSHAP reasons on every customer) and
takes new features cheaply. It is not more accurate: BG/NBD ties it, and logistic regression is
ahead by 0.01-0.02 PR-AUC in each of the four test months. A simpler model would be just as
defensible.

**Lapsed customers** (silent more than 90 days at the snapshot), same test months. LightGBM
never trained on them; BG/NBD scores them in production.

| Silence | Customers | Observed churn | LightGBM | BG/NBD |
|---|---|---|---|---|
| 91-180 days | 3,052 | 64.6% | 49.6% | 63.6% |
| 181-365 days | 6,359 | 79.9% | 56.1% | 80.2% |
| Over 365 days | 2,951 | 92.5% | 63.3% | 90.6% |

**90-day revenue per customer**, same test months:

| Model | MAE | RMSE | Spearman | Top-20% capture |
|---|---|---|---|---|
| Run-rate rule | £813 | £3,312 | 0.51 | 67.0% |
| BG/NBD x Gamma-Gamma | £554 | £2,250 | 0.60 | 70.6% |
| LightGBM hurdle | £570 | £2,629 | 0.59 | 70.5% |

**Weekly revenue, 13 weeks ahead**, nine rolling origins:

| Model | MASE | Quarter-total error | 80% coverage | 95% coverage |
|---|---|---|---|---|
| **Harmonic regression (selected)** | **1.077** | 11.8% | 94% | 99% |
| Seasonal naive + YoY growth | 1.182 | 10.2% | 74% | 83% |
| Seasonal naive | 1.184 | **6.7%** | 72% | 94% |
| ETS, damped trend | 1.394 | 14.6% | 88% | 97% |

The harmonic model was selected on weekly MASE, and its parameters were tuned on the same
backtest periods, so its lead there is optimistic. For the number a business plans to, the
quarter total, "same weeks last year" was more accurate. Treat the forecast page as the
weekly shape, not a better quarter total.

**Campaign economics**, under a 40% margin, 10% voucher, £3 contact, and save rates of 15%
for active and 5% for lapsed customers (planning assumptions, not measurements):

| Rule | Contacts | Expected profit |
|---|---|---|
| Contact everyone | 5,853 | −£31,277 |
| Churn probability above 0.5 | 4,242 | £2,615 |
| Top 20% by churn risk | 1,171 | £490 |
| **Expected profit above zero** | **1,907** | **£7,092** |

Those profits hold only if the save rates do. The planned list breaks even if 9.8% of at-risk
active customers and 3.1% of lapsed ones come back; at 5% for everyone it loses £3,043. With a
£5,000 budget the optimiser picks 377 customers (278 active, 99 lapsed) for £3,642 expected.
A one-in-five holdout on that list detects only a 16.8% uplift against a planned 8.9%; the
full 1,907-customer list detects 7.2%, so the test belongs on the full list.

More: [`docs/key_findings.md`](docs/key_findings.md) (all findings),
[`docs/model_card.md`](docs/model_card.md) (intended use and limits),
[`docs/decisions.md`](docs/decisions.md) (design decisions and the alternatives rejected),
[`docs/article.md`](docs/article.md) (the project as a case-study article).

## Limitations

- **No client yet.** Both sample briefs use public data. No campaign has been run, so every
  profit figure rests on an assumed save rate.
- **One reference retailer, one transfer test.** Models were built on a single wholesale-heavy
  UK business and checked on one other (CDNOW, an old music shop whose customers all joined in
  early 1997). That shows the client path can hold up on another business; it is not a
  measured error rate for a modern store. For a new store the churn model is a transferred
  starting point; value models are refitted on the store's data.
- **The save rate is not learned.** No observational data identifies what a contact causes.
  The uplift section is a simulation, labelled as one, showing the method that would be used
  once a randomised campaign exists.
- **Not yet a multi-client product.** No accounts, no stored client history, no Shopify
  connection; a client's file is analysed in one session. One-time buyers get no P(alive),
  because BG/NBD cannot estimate it for them.
- **Data ends in December 2011.** Patterns such as the Christmas closure are specific to this
  business.
- **Batch, not real time.** Scoring runs on a snapshot; the API scores on request but nothing
  streams.

## Repository map

| Path | Contents |
|---|---|
| `src/hub/ingestion`, `sql/gold` | Download, bronze, silver (contracts), gold (DuckDB SQL) |
| `src/hub/features` | Point-in-time snapshots, feature engineering, online feature parity |
| `src/hub/analytics` | Metrics, cohorts, seasonality, baskets, segmentation reports |
| `src/hub/models` | BG/NBD, churn and value models, explanations, survival, forecasting, training runner |
| `src/hub/decision` | Expected-profit targeting, budget allocation, experiment sizing, uplift simulation |
| `src/hub/api`, `src/hub/monitoring`, `src/hub/reporting` | Serving, drift, PDF briefs |
| `app/` | Streamlit dashboard |
| `site/` | Landing page |
| `notebooks/` | Four executed analysis notebooks |
| `docs/` | Case study, metrics dictionary, findings, model card, decisions, monitoring, deployment |

## Licence and data

Code © Munaza Tariq, all rights reserved: published to be read and evaluated, not reused
without permission ([`LICENSE`](LICENSE)). The reference dataset is Online Retail II by Daqing
Chen, UCI Machine Learning Repository, licensed CC BY 4.0; the Shopify-layout sample is the
same orders with simulated discount codes.
