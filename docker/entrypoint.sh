#!/bin/sh
# Start one of the two services. Anything else is run as a command (e.g. a shell).
set -e

case "$1" in
  api)
    exec uvicorn hub.api.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers "${WORKERS:-2}"
    ;;
  dashboard)
    exec streamlit run app/streamlit_app.py --server.port "${PORT:-8501}" --server.address 0.0.0.0
    ;;
  *)
    exec "$@"
    ;;
esac
