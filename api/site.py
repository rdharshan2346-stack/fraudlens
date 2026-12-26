"""Entry point for a public demo: the built web app at /, the API under /api.

    cd frontend && npm run build && cd ..
    FRAUD_DEMO=1 uvicorn api.site:app --host 0.0.0.0 --port 8000

It refuses to start without demo mode, so the saved history of a normal install can
never be put on a public address by mistake.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles

from api import demo

if not demo.enabled():
    raise RuntimeError("api.site serves the public demo only. Set FRAUD_DEMO=1, or run api.main:app for local use.")

DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if not (DIST / "index.html").is_file():
    raise RuntimeError("The web app is not built. Run: cd frontend && npm install && npm run build")

from api.main import app as api_app  # noqa: E402  (loads the models, so checked after the above)

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=demo.allowed_hosts())
app.mount("/api", api_app)
app.mount("/", StaticFiles(directory=DIST, html=True))
