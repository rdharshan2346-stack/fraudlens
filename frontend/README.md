# Fraud Desk (frontend)

React + Vite + Tailwind, talking to the FastAPI service in `../api`.

## Run it

From the project root, double-click `start.bat` (or run `.\start.bat`). It starts the API and the
frontend in two windows and opens the browser. Close those two windows to stop.

Or start them yourself:

```bash
# terminal 1, project root
.venv\Scripts\python -m uvicorn api.main:app --port 8000
# terminal 2
cd frontend
npm install
npm run dev        # http://localhost:5173
```

## How it connects

- All data calls are in `src/api.js`: `GET /api/health` and `POST /api/predict`, which
  `vite.config.js` proxies to `http://127.0.0.1:8000`. A deployed build would need the same route on
  its web server.
- The Results page is built from `../results/final.csv`, and the limitations on the About page from
  `../README.md`, so both update when those files change.
