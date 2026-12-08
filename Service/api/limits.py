"""Apply admission and body limits before multipart parsing."""

from fastapi import HTTPException
from starlette.responses import JSONResponse

from Service.common.safety import LIMITS


class RequestLimitsMiddleware:
    def __init__(self, app, limits=LIMITS):
        self.app = app
        self.limits = limits
        self.active = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/algorithm/api/"):
            await self.app(scope, receive, send)
            return
        headers = {}
        for key, value in scope.get("headers", []):
            headers.setdefault(key.lower(), []).append(value)
        if self.active >= self.limits.max_http_requests:
            response = JSONResponse({"detail": "Request capacity reached"}, status_code=503,
                                    headers={"Retry-After": "1"})
            await response(scope, receive, send)
            return
        # Allow multipart boundaries/fields in addition to the image budget.
        max_body_bytes = self.limits.max_upload_bytes + 64 * 1024
        try:
            lengths = headers.get(b"content-length", [])
            if len(lengths) > 1:
                raise ValueError("Duplicate Content-Length")
            length = int(lengths[0]) if lengths else 0
            if length < 0:
                raise ValueError("Negative Content-Length")
        except ValueError:
            response = JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
            await response(scope, receive, send)
            return
        if length > max_body_bytes:
            response = JSONResponse({"detail": "Request body exceeds the size limit"},
                                    status_code=413)
            await response(scope, receive, send)
            return
        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > max_body_bytes:
                    raise HTTPException(status_code=413,
                                        detail="Request body exceeds the size limit")
            return message

        self.active += 1
        try:
            await self.app(scope, bounded_receive, send)
        finally:
            self.active -= 1
