"""Latency of POST /predict over N sequential HTTP requests against a running server."""
import json
import statistics
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8000/predict"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
body = json.dumps({
    "step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1231006815",
    "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0, "nameDest": "C1666544295",
    "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
}).encode()


def call():
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    t = time.perf_counter()
    urllib.request.urlopen(req).read()
    return (time.perf_counter() - t) * 1000


for _ in range(20):  # warm-up, excluded
    call()
lat = sorted(call() for _ in range(N))
print(f"n={N} mean={statistics.mean(lat):.1f}ms p50={lat[N//2]:.1f}ms "
      f"p95={lat[int(N*0.95)-1]:.1f}ms max={lat[-1]:.1f}ms")
