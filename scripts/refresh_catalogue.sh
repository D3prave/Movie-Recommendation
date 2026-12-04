#!/bin/bash
# Incrementally refresh data/movies.parquet from TMDB. Meant for launchd or cron.
# Uses the repo's .venv if there is one, and appends output to data/refresh.log.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python

{
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') refresh start"
  "$PY" scripts/build_catalogue.py --refresh "$@"
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') refresh done"
} >> data/refresh.log 2>&1
