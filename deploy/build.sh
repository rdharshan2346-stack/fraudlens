#!/usr/bin/env bash
# Render build step: Python packages, then the data and model files, then the web app.
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -r requirements-deploy.txt
python deploy/download_assets.py

cd frontend
npm ci --include=dev
npm run build
