# One image, two entry points: the scoring API and the dashboard.
# It ships the committed model bundle and aggregates, so it serves without the warehouse.
#   docker build -t intelligence-hub .
#   docker run -p 8000:8000 intelligence-hub            # API
#   docker run -p 8501:8501 intelligence-hub dashboard  # dashboard

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first, so code changes do not reinstall them. Serving only: no training extras.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

COPY app ./app
COPY .streamlit ./.streamlit
COPY artifacts ./artifacts
COPY reports ./reports
COPY data/sample ./data/sample

RUN useradd --create-home --uid 1000 hub && chown -R hub /app
USER hub

COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || curl -fsS http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["entrypoint.sh"]
CMD ["api"]
