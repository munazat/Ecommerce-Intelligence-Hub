# Deployment

Everything the API, dashboard and briefs need is committed: the model bundle, scored
customers, forecasts and dashboard aggregates. None of the options below needs the dataset.

## Docker (API and dashboard)

```bash
docker compose up --build
```

- API: http://localhost:8000/docs
- Dashboard: http://localhost:8501

Set `HUB_API_KEY` to require an `X-API-Key` header on every endpoint except `/health`:

```bash
HUB_API_KEY=change-me docker compose up
```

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
- set `HUB_API_KEY` on any deployed API and serve it behind HTTPS.
