"""Demo mode, for a public copy of the app: set FRAUD_DEMO=1. Off by default.

There is no login, so anything saved on the server could be read or deleted by any
visitor. In demo mode the server saves nothing (the web app keeps each visitor's
history in their own browser), uploads are smaller and requests are rate limited.
The limits are held in memory, so they apply to one server process.
"""
import ipaddress
import logging
import math
import os
import threading
import time
from collections import deque

from fastapi.responses import JSONResponse

UPLOAD_MAX_ROWS = 1_000
UPLOAD_MAX_BYTES = 512 * 1024
# largest request body, including the few hundred bytes a multipart upload adds
BODY_MAX_BYTES = {"/predict": 4 * 1024, "/upload": UPLOAD_MAX_BYTES + 16 * 1024}
# per minute: (one visitor, all visitors together)
RATE_LIMITS = {"/predict": (30, 120), "/upload": (3, 10)}
MAX_TRACKED = 10_000


def enabled() -> bool:
    return os.environ.get("FRAUD_DEMO") == "1"


def allowed_hosts() -> list[str]:
    """Host names the server answers to. A public copy adds its own in FRAUD_ALLOWED_HOSTS;
    Render's own name for the service (RENDER_EXTERNAL_HOSTNAME) is added for you."""
    extra = []
    if enabled():
        extra = os.environ.get("FRAUD_ALLOWED_HOSTS", "").split(",")
        extra.append(os.environ.get("RENDER_EXTERNAL_HOSTNAME", ""))
    return ["127.0.0.1", "localhost"] + [h.strip() for h in extra if h.strip()]


def _one_visitor(address: str) -> str:
    """An IPv6 user is normally given a whole /64 and can change address at will."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return "unknown"  # one shared allowance, so made-up text buys nothing
    if ip.version == 6:
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


def visitor(scope) -> str:
    """The caller's address. Behind a host's proxies every caller has the proxy's
    address, so set FRAUD_PROXY_HOPS to the number of proxies that add to
    X-Forwarded-For. Entries further left are sent by the caller and can be faked."""
    hops = int(os.environ.get("FRAUD_PROXY_HOPS") or 0)
    if hops:
        forwarded = [
            entry.strip()
            for name, value in scope["headers"] if name == b"x-forwarded-for"
            for entry in value.decode("latin-1").split(",")
        ]
        if len(forwarded) >= hops:
            return _one_visitor(forwarded[-hops])
    client = scope.get("client")
    return _one_visitor(client[0]) if client else "unknown"


class RateLimiter:
    """Sliding one-minute window. Refused requests do not count."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.hits: dict[tuple, deque] = {}
        self.lock = threading.Lock()

    def _recent(self, key, now) -> deque:
        hits = self.hits.setdefault(key, deque())
        while hits and hits[0] <= now - 60:
            hits.popleft()
        return hits

    def wait(self, path: str, who: str) -> int:
        """0 if the request may go ahead (and is counted), else seconds to wait."""
        one, everyone = RATE_LIMITS[path]
        with self.lock:
            now = self.clock()
            if len(self.hits) > MAX_TRACKED:  # forget visitors who have gone quiet
                self.hits = {k: v for k, v in self.hits.items() if v and v[-1] > now - 60}
            own, all_of_them = self._recent((path, who), now), self._recent((path, None), now)
            for hits, limit in ((own, one), (all_of_them, everyone)):
                if len(hits) >= limit:
                    return max(1, math.ceil(hits[0] + 60 - now))
            own.append(now)
            all_of_them.append(now)
            return 0


limiter = RateLimiter()

VISITOR_CHECKS = 3  # requests logged after each start, to set FRAUD_PROXY_HOPS by


class DemoGuard:
    """Refuses oversized or too frequent requests before their body is read."""

    def __init__(self, app):
        self.app = app
        self.logged = 0

    def _log_visitor(self, scope):
        if self.logged >= VISITOR_CHECKS:
            return
        self.logged += 1
        forwarded = b", ".join(v for k, v in scope["headers"] if k == b"x-forwarded-for")
        logging.getLogger("uvicorn.error").info(
            "visitor check: X-Forwarded-For=%r, counted as %s", forwarded.decode("latin-1")[:300], visitor(scope))

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST" and enabled():
            refusal = self._refusal(scope)
            if refusal:
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)

    def _refusal(self, scope):
        path = scope["path"].removeprefix(scope.get("root_path", ""))  # "/api" when mounted
        # Refuse every other POST instead of passing it on: the router also accepts
        # near misses such as "/predict" followed by a newline, which would skip the limits.
        if path not in RATE_LIMITS:
            return JSONResponse({"detail": "Not Found"}, 404)
        length = dict(scope["headers"]).get(b"content-length", b"")
        if not length.isdigit():
            return JSONResponse({"detail": "Send the request with a Content-Length."}, 411)
        if int(length) > BODY_MAX_BYTES[path]:
            what = "file" if path == "/upload" else "request"
            limit = UPLOAD_MAX_BYTES if path == "/upload" else BODY_MAX_BYTES[path]
            return JSONResponse({"detail": f"The {what} is larger than the demo's limit of {limit // 1024} KB."}, 413)
        self._log_visitor(scope)
        seconds = limiter.wait(path, visitor(scope))
        if seconds:
            message = f"Too many requests for the demo. Try again in {seconds} seconds."
            return JSONResponse({"detail": message}, 429, {"Retry-After": str(seconds)})
        return None
