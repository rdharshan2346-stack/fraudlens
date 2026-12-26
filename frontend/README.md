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

- All data calls are in `src/api.js`: `/api/health`, `/api/predict`, `/api/history` and
  `/api/upload`, which `vite.config.js` proxies to `http://127.0.0.1:8000`. A deployed build would
  need the same route on its web server, sending `Host: 127.0.0.1` to the API.
- **Check** shows two scores, "uses balances" and "no balances". The second needs the files described
  under "No-balance model" in the root README; without them its card says so.
- **History** shows the checks saved by the API, with both scores, so it survives a browser restart.
- **Upload** scores a PaySim-format CSV with the model that uses balances and lets you download the
  results.
- In demo mode (root README, "Public demo mode") History is kept in the browser instead, and uploads
  are smaller.
- There is no login. With `npm run dev -- --host`, anyone on your network can use the app,
  including reading and clearing History.
- The Results page is built from `../results/final.csv` and `../results/model_c_*.csv`, and the limitations on the About page from
  `../README.md`, so both update when those files change.
