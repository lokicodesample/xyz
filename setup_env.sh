#!/usr/bin/env bash
set -euo pipefail

echo "=== Setting up GeoVision AI (Project 1) ==="

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

if [ ! -d ".venv" ]; then
  echo "[1/5] Creating virtual environment (.venv)..."
  "$PYTHON_BIN" -m venv .venv
else
  echo "[1/5] Virtual environment (.venv) already exists."
fi

source .venv/bin/activate
echo "[2/5] Upgrading pip..."
python -m pip install --upgrade pip

echo "[3/5] Installing packages from requirements.txt..."
pip install -r requirements.txt

echo "[4/5] Registering Jupyter kernel..."
python -m ipykernel install --user --name=geovision-env --display-name="GeoVision AI (.venv)"

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "[5/5] Created .env from .env.example."
fi

echo ""
echo "Setup complete! Activate with: source .venv/bin/activate"
echo "Run notebook: jupyter notebook notebooks/01_geovision_end_to_end.ipynb"
echo "Start API:    uvicorn app.main:app --reload --port 8000"
