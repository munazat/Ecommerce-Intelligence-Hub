# Ecommerce Intelligence Hub

[![CI](https://github.com/munazat/Ecommerce-Intelligence-Hub/actions/workflows/ci.yml/badge.svg)](https://github.com/munazat/Ecommerce-Intelligence-Hub/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-254-2a9d8f)
![Coverage](https://img.shields.io/badge/coverage-71%25-2a9d8f)

**Customer retention analytics for online retailers.** Upload an order export and get every
customer scored for churn risk and 90-day value, a contact list that only includes people
worth the cost of contacting, a revenue forecast with honest intervals, and a two-page brief
for the board.

![Campaign optimizer](docs/images/dashboard_campaign.png)

| | |
|---|---|
| **Sample briefs** | [Reference retailer (PDF)](reports/executive_summary_reference.pdf) · [Sample Shopify store (PDF)](reports/executive_summary_sample_client.pdf) |
| **Dashboard** | `make dashboard` or `docker compose up`, then open http://localhost:8501 |
| **API** | `make api`, then open http://localhost:8000/docs |
| **Landing page** | [`site/`](site/) (static, deployable to GitHub Pages) |

---

## What it answers

| Question | How | Result on the reference retailer |
|---|---|---|
| Who will stop buying? | LightGBM churn model, benchmarked against BG/NBD, logistic regression and a recency rule | PR-AUC 0.639 vs 0.469 for the recency rule; 1.96x lift in the riskiest decile |
| What is each customer worth? | Hurdle model: P(buys) x expected spend, plus BG/NBD x Gamma-Gamma | MAE £554 per customer vs £813 for a run-rate rule; top 20% of predictions capture 71% of revenue |
| Whom should we contact? | Expected-profit targeting with a budget optimiser and experiment sizing | +£14.7k expected vs −£21k for "contact everyone", with 404 fewer contacts than the usual 50% rule |
| What should we offer them? | Item-item co-purchase recommendations, products the customer has not bought yet | 25.1% of customers bought one of their top 5 within 90 days, vs 19.9% for best-sellers |
| What will next quarter bring? | Four models compared on 9 rolling origins; selection rule fixed in advance | £1.81m (80% range £1.58m-£2.06m), 9% lower MASE than seasonal naive, 94% interval coverage |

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
- **Assumptions are visible.** The save rate, margin, voucher and contact cost behind every
  campaign number are on screen and adjustable. The save rate is an assumption until the
  built-in holdout measures it, and the product says so.
- **Drift is watched.** PSI and KS checks against the evaluation snapshot before each
  scoring run, with a written retraining policy ([`docs/monitoring.md`](docs/monitoring.md)).

## The product

| Surface | What it does |
|---|---|
| **Dashboard** ([`app/`](app/)) | Executive overview, cohorts, segments, Customer 360 with reasons for each score, campaign optimizer, forecast, model health, and an upload page that analyses a new store's export and returns the PDF brief |
| **PDF briefs** ([`src/hub/reporting/`](src/hub/reporting/)) | Two pages: KPIs, plain-English findings computed from the data, recommended actions, charts, assumptions and method |
| **REST API** ([`src/hub/api/`](src/hub/api/)) | Score customers from features or raw order lines, look up a customer, plan a campaign under a budget, fetch the forecast. Optional API-key auth |
| **Bring your own data** ([`src/hub/onboarding.py`](src/hub/onboarding.py)) | Shopify, WooCommerce or generic CSV/Excel; columns mapped automatically; refunds recognised; value models refitted on the store's own history |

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
| Delivery | Docker, docker compose, GitHub Actions (lint, 254 tests with a 70% coverage floor, image build and smoke test) |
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
takes new features cheaply. BG/NBD is just as accurate, and that is reported rather than hidden.

**90-day revenue per customer**, same test months:

| Model | MAE | RMSE | Spearman | Top-20% capture |
|---|---|---|---|---|
| Run-rate rule | £813 | £3,312 | 0.51 | 67.0% |
| BG/NBD x Gamma-Gamma | £554 | £2,250 | 0.60 | 70.6% |
| LightGBM hurdle | £570 | £2,629 | 0.59 | 70.5% |

**Weekly revenue, 13 weeks ahead**, nine rolling origins:

| Model | MASE | sMAPE | 80% coverage | 95% coverage |
|---|---|---|---|---|
| **Harmonic regression (selected)** | **1.077** | 18.6% | 94% | 99% |
| Seasonal naive + YoY growth | 1.182 | 20.7% | 74% | 83% |
| Seasonal naive | 1.184 | 20.4% | 72% | 94% |
| ETS, damped trend | 1.394 | 23.3% | 88% | 97% |

**Campaign economics**, under a 40% margin, 10% voucher, £3 contact and 15% save rate:

| Rule | Contacts | Expected profit |
|---|---|---|
| Contact everyone | 5,853 | −£20,976 |
| Churn probability above 0.5 | 4,091 | £14,272 |
| Top 20% by churn risk | 1,171 | £2,143 |
| **Expected profit above zero** | **3,687** | **£14,683** |

With a £5,000 budget the optimiser picks 274 customers for £3,781 expected profit. A
one-in-five holdout on a list that size detects only a 20.7% uplift against a planned 10.5%,
so the brief recommends testing on the full profitable list. That kind of check is why the
tool is safe to act on.

More: [`docs/key_findings.md`](docs/key_findings.md) (all findings),
[`docs/model_card.md`](docs/model_card.md) (intended use and limits),
[`docs/decisions.md`](docs/decisions.md) (design decisions and the alternatives rejected),
[`docs/article.md`](docs/article.md) (the project as a case-study article).

## Limitations

- **One reference retailer.** Models were validated on a single wholesale-heavy UK business.
  For a new store the churn model is a transferred starting point; value models are refitted
  on the store's data, and the brief warns when its purchase rhythm differs from the reference.
- **The save rate is not learned.** No observational data identifies what a contact causes.
  The uplift section is a simulation, labelled as one, showing the method that would be used
  once a randomised campaign exists.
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

Code © Munaza Tariq. The reference dataset is Online Retail II by Daqing Chen, UCI Machine
Learning Repository, licensed CC BY 4.0.
