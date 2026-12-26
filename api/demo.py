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


def on_render() -> bool:
    return os.environ.get("RENDER") == "true"  # Render sets this on every service


def _ip(text: str):
    """The address written in `text`, or None."""
    if "%" in text:  # an IPv6 zone is free text
        return None
    try:
        return ipaddress.ip_address(text.strip())
    except ValueError:
        return None


def _one_visitor(address: str) -> str:
    """An IPv6 user is normally given a whole /64 and can change address at will."""
    ip = _ip(address)
    if ip is None:
        return "unknown"  # one shared allowance, so made-up text buys nothing
    if ip.version == 6:
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


def _headers(scope, wanted: bytes) -> list[str]:
    return [value.decode("latin-1") for name, value in scope["headers"] if name == wanted]


def visitor(scope) -> tuple[str, str]:
    """(who to count the request against, where that was read from).

    A header is believed only where something in front of the app is known to write it.

    On Render every public request passes through Cloudflare, which puts the caller's
    address in CF-Connecting-IP. X-Forwarded-For is not used there: it holds whatever the
    caller sent, followed by proxy addresses.

    Elsewhere CF-Connecting-IP is ignored, since any caller can send it. Behind your own
    proxies set FRAUD_PROXY_HOPS to the number that add to X-Forwarded-For; entries
    further left are sent by the caller.

    Otherwise the address of the connection is used. Behind a proxy that makes visitors
    share an allowance: strict, but nobody can fake it. This relies on uvicorn running
    with --no-proxy-headers, so that it does not rewrite that address from a header.
    """
    client = scope.get("client")
    connection = client[0] if client else ""
    if on_render():
        values = _headers(scope, b"cf-connecting-ip")
        if len(values) == 1 and _ip(values[0]):
            return _one_visitor(values[0]), "CF-Connecting-IP"
        problem = "unusable" if values else "no"
        return _one_visitor(connection), f"the connection ({problem} CF-Connecting-IP)"
    hops = int(os.environ.get("FRAUD_PROXY_HOPS") or 0)
    if hops:
        forwarded = [entry for value in _headers(scope, b"x-forwarded-for") for entry in value.split(",")]
        if len(forwarded) >= hops:
            return _one_visitor(forwarded[-hops]), "X-Forwarded-For"
    return _one_visitor(connection), "the connection"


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

VISITOR_CHECKS = 3  # requests logged after each start, to check addresses are read correctly


class DemoGuard:
    """Refuses oversized or too frequent requests before their body is read."""

    def __init__(self, app):
        self.app = app
        self.logged = 0

    def _log_visitor(self, scope):
        if self.logged >= VISITOR_CHECKS:
            return
        self.logged += 1
        who, source = visitor(scope)
        logging.getLogger("uvicorn.error").info(
            "visitor check: counted as %s, read from %s; X-Forwarded-For=%r",
            who, source, ", ".join(_headers(scope, b"x-forwarded-for"))[:300])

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
        seconds = limiter.wait(path, visitor(scope)[0])
        if seconds:
            message = f"Too many requests for the demo. Try again in {seconds} seconds."
            return JSONResponse({"detail": message}, 429, {"Retry-After": str(seconds)})
        return None
