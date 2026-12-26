#!/usr/bin/env bash
# Bootstrap a development environment: virtualenv, install, tests.
# Works in Git Bash (Windows), Linux, and macOS.
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
  python -m venv .venv
fi

if [ -d .venv/Scripts ]; then
  PIP=".venv/Scripts/pip"
  PYTHON=".venv/Scripts/python"
else
  PIP=".venv/bin/pip"
  PYTHON=".venv/bin/python"
fi

"$PIP" install -e ".[dev,api,classic]"
"$PYTHON" -m ruff check .
"$PYTHON" -m pytest

echo ""
echo "Python environment ready. Frontend:"
echo "  cd apps/web && npm ci && npm run dev"
