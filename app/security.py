"""Small, bounded guard for the public CPU inference endpoints.

The quota is intentionally global: the hosting proxy's client IP headers are not
trusted, and a single worker serves this portfolio demo.
"""

from collections import deque
from threading import Lock
from time import monotonic

from starlette.responses import JSONResponse


class PublicInferenceGuard:
    def __init__(self, app, max_body_bytes=128 * 1024, max_inflight=4, requests_per_minute=120):
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.max_inflight = max_inflight
        self.requests_per_minute = requests_per_minute
        self._lock = Lock()
        self._recent = deque()
        self._inflight = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith("/api/v1/predict"):
            await self.app(scope, receive, send)
            return

        now = monotonic()
        with self._lock:
            while self._recent and self._recent[0] <= now - 60:
                self._recent.popleft()
            permitted = len(self._recent) < self.requests_per_minute and self._inflight < self.max_inflight
            if permitted:
                self._recent.append(now)
                self._inflight += 1
        if not permitted:
            await JSONResponse({"detail": "Inference is busy; retry shortly."}, status_code=429)(scope, receive, send)
            return

        try:
            for key, value in scope["headers"]:
                if key.lower() == b"content-length":
                    try:
                        if int(value) > self.max_body_bytes:
                            await JSONResponse({"detail": "Request body is too large."}, status_code=413)(scope, receive, send)
                            return
                    except ValueError:
                        await JSONResponse({"detail": "Invalid content length."}, status_code=400)(scope, receive, send)
                        return

            chunks = []
            size = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                size += len(chunk)
                if size > self.max_body_bytes:
                    await JSONResponse({"detail": "Request body is too large."}, status_code=413)(scope, receive, send)
                    return
                chunks.append(chunk)
                if not message.get("more_body", False):
                    break

            body = b"".join(chunks)
            replayed = False

            async def replay_receive():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay_receive, send)
        finally:
            with self._lock:
                self._inflight -= 1
