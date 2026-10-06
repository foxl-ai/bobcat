"""Minimal client for a Bobcat server (TypeSafe-compatible POST /v1/systemone).

Standard library only, so the demos run in any venv. The server URL comes from
BOBCAT_URL (default http://127.0.0.1:8000); when BOBCAT_EDGE_SECRET is set it is sent as
the origin's shared-secret header. Each call returns the parsed reply plus the wall-clock
time and the server's own engine time.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8000"


class BobcatClient:
    def __init__(self, url: str | None = None, model: str = "bobcat-1.1",
                 secret: str | None = None, timeout: float = 60.0):
        self.url = (url or os.environ.get("BOBCAT_URL") or DEFAULT_URL).rstrip("/")
        self.model = model
        self.secret = secret if secret is not None else os.environ.get("BOBCAT_EDGE_SECRET")
        self.timeout = timeout

    def ask(self, state, questions: dict) -> dict:
        body = json.dumps({"model": self.model, "state": state, "questions": questions},
                          ensure_ascii=False).encode()
        headers = {"content-type": "application/json"}
        if self.secret:
            headers["x-bobcat-edge-secret"] = self.secret
        request = urllib.request.Request(f"{self.url}/v1/systemone", data=body,
                                         headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                payload = json.loads(reply.read())
                engine_ms = float(reply.headers.get("x-bobcat-engine-ms", "nan"))
                route = reply.headers.get("x-bobcat-route")
                status = reply.status
        except urllib.error.HTTPError as error:
            payload = {"detail": error.read().decode()[:300]}
            engine_ms, status, route = float("nan"), error.code, None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            # A timeout or dropped connection is a failed decision (status 0), not a crash;
            # the caller counts it and falls back.
            payload = {"detail": f"{type(error).__name__}: {error}"[:300]}
            engine_ms, status, route = float("nan"), 0, None
        return {"status": status, "answers": payload.get("answers", {}),
                "usage": payload.get("usage"), "detail": payload.get("detail"),
                "client_ms": (time.perf_counter() - started) * 1000, "engine_ms": engine_ms,
                # the model that answered, and per question which tier (routed service)
                "model": payload.get("model"), "route": route.split(",") if route else None}


def top(answer: dict) -> str | None:
    """The chosen label of a Choice/Score answer, or 'true'/'false' for a Noul (p > 0.5)."""
    if not answer:
        return None
    if answer["type"] == "noul":
        return "true" if answer["noul"] > 0.5 else "false"
    if answer["type"] == "choice":
        return answer["choice"]
    probabilities = answer["probabilities"]
    return max(probabilities, key=probabilities.get)


def percentile(values, q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]
