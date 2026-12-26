# Fraud Desk (frontend)

React + Vite + Tailwind. Runs on sample data; the Python API is not needed.

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
```

- All data calls are in `src/api.js`. To use the real API, change that file only (see the comment at
  the top). `vite.config.js` already proxies `/api` to `http://127.0.0.1:8000` during `npm run dev`.
  A deployed build would need the same route on its web server.
- The Results page is built from `../results/final.csv`, and the limitations on the About page from
  `../README.md`, so both update when those files change.
- Add `?fail=predict`, `?fail=results` or `?fail=about` before the `#` to see the error states.
