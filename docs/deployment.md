# Deployment

Everything the API, dashboard and briefs need is committed: the model bundle, scored
customers, forecasts and dashboard aggregates. None of the options below needs the dataset.

## Docker (API and dashboard)

```bash
docker compose up --build
```

- API: http://localhost:8000/docs
- Dashboard: http://localhost:8501

The API is closed by default: every endpoint except `/health` answers 503 until a key is set.

| Variable | Effect |
|---|---|
| `HUB_API_KEYS` | Comma-separated keys, one per client; requests need a matching `X-API-Key` header (`HUB_API_KEY` also works for one key) |
| `HUB_ALLOW_OPEN=1` | No key needed. For a local demo only; `make api` sets it |
| `HUB_RATE_LIMIT` | Requests per minute per key, default 120; more get 429 |
| `HUB_CORS_ORIGINS` | Browser origins allowed to call the API; none by default |

```bash
HUB_API_KEYS=client-a-key,client-b-key docker compose up
HUB_ALLOW_OPEN=1 docker compose up      # local demo, no key
```

The rate limit is kept in each worker's memory, so with several workers or replicas the
effective limit is per worker; put a gateway in front for a shared limit.

The image runs as a non-root user and has a health check. One image serves both: the
container argument picks `api` or `dashboard`. `PORT` and `WORKERS` are honoured, which suits
platforms such as Render, Railway, Fly.io and Cloud Run.

CI builds the image on every push to `main` and smoke-tests both services.

## Streamlit Community Cloud (dashboard only)

1. Sign in at share.streamlit.io with the GitHub account that owns the repository.
2. New app: repository `munazat/Ecommerce-Intelligence-Hub`, branch `main`, main file
   `app/streamlit_app.py`.
3. Deploy. Dependencies install from `pyproject.toml` and `uv.lock`; the theme comes from
   `.streamlit/config.toml`.

The free tier has about 1 GB of memory, which is enough: the app holds roughly 50 MB of data.

## Landing site (GitHub Pages)

1. Repository Settings > Pages > Build and deployment > Source: **GitHub Actions**.
2. Actions > **Site** > Run workflow.
3. To redeploy on every change, add a `push` trigger on `site/**` in
   `.github/workflows/pages.yml`.

Before sharing the site, set the contact button: edit `CONTACT_URL` at the top of
`site/main.js` (an email `mailto:` link or a booking page).

## Refreshing for a new month of data

```bash
make data           # rebuild the warehouse from the source files
make models         # retrain, evaluate and rescore
make reports        # decision report, drift report, PDF briefs
make dashboard-data # dashboard aggregates
```

Check `reports/monitoring.html` before trusting a new scoring run; the retraining policy is in
[`monitoring.md`](monitoring.md).

## Client data

The upload page and `make brief` process files in memory and write only the PDF. For client
engagements:

- ask for customer identifiers to be hashed before export; results are unaffected;
- do not commit client exports or briefs (`data/` and `reports/*.pdf` are ignored apart from
  the samples);
- set `HUB_API_KEYS` on any deployed API, never `HUB_ALLOW_OPEN`, and serve it behind HTTPS.

## Dependency advisories

CI audits every locked dependency with `pip-audit` and fails on any known vulnerability, with
two exceptions that have no fixed release at the time of writing:

| Package | Version | Advisory | How this project uses it |
|---|---|---|---|
| LightGBM | 4.7.0 | CVE-2026-92786 | Models are loaded only from this project's own `artifacts/models`; no model file is ever accepted from a user |
| Pillow | 13.0.0 | CVE-2026-137940 | Indirectly, through the PDF, chart and dashboard libraries; users upload CSV or Excel files, never images |

Remove the `--ignore-vuln` flags in `.github/workflows/ci.yml` once fixed releases exist and
`uv lock --upgrade-package lightgbm --upgrade-package pillow` picks them up.
