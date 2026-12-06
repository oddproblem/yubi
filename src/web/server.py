"""
Minimal HTTP server for the web UI, built on the standard library only.

  GET  /                 -> the single-page UI (static/index.html)
  GET  /api/meta         -> enums, limits, cache stats
  GET  /api/health       -> {"status": "ok"}
  POST /api/<route>      -> api.ROUTES[route](json_body)

No framework, no extra dependency, nothing fetched from the internet: the
container that runs the tests can serve the UI as is.

Error contract: bad input -> 400 with {"error": message}; unknown route ->
404; body too large -> 413; anything unexpected -> 500 with a generic
message (details go to the server log, never to the client).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.web import api

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 256 * 1024
SOCKET_TIMEOUT_S = 15  # a client that stops sending mid-body is dropped, not waited on forever
log = logging.getLogger("yubi.web")


def _clean(obj):
    """Make NumPy scalars and non-finite floats JSON-safe."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


class Handler(BaseHTTPRequestHandler):
    server_version = "yubi-valuation/1.0"
    timeout = SOCKET_TIMEOUT_S

    # -- helpers -------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "script-src 'self' 'unsafe-inline'; img-src 'self' data:")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(_clean(payload), allow_nan=False).encode()
        self._send(status, body, "application/json")

    def log_message(self, fmt, *args):  # route access logs through logging
        log.info("%s %s", self.address_string(), fmt % args)

    # -- verbs ---------------------------------------------------------
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, (STATIC_DIR / "index.html").read_bytes(),
                       "text/html; charset=utf-8")
        elif path == "/api/health":
            self._json(HTTPStatus.OK, {"status": "ok"})
        elif path == "/api/meta":
            self._json(HTTPStatus.OK, api.meta())
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        route = path[len("/api/"):] if path.startswith("/api/") else None
        handler = api.ROUTES.get(route) if route else None
        if handler is None:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
            return
        if length < 0:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
            return
        if length > MAX_BODY_BYTES:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                       {"error": f"body must be at most {MAX_BODY_BYTES} bytes"})
            return
        try:
            raw = self.rfile.read(length) if length else b"{}"
        except OSError:  # includes socket timeout: client sent less than it announced
            self.close_connection = True
            return
        if len(raw) < length:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "body shorter than Content-Length"})
            return
        try:
            params = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            # ValueError covers JSONDecodeError and integers past Python's
            # digit limit; RecursionError covers pathologically deep nesting.
            self._json(HTTPStatus.BAD_REQUEST, {"error": "body must be valid JSON"})
            return
        try:
            self._json(HTTPStatus.OK, handler(params))
        except api.ApiError as e:
            self._json(e.status, {"error": str(e)})
        except Exception:
            log.error("unhandled error on %s\n%s", path, traceback.format_exc())
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal error"})


    def _method_not_allowed(self):
        self._json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method not allowed"})

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _method_not_allowed


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m src.web", description="Serve the valuation UI.")
    p.add_argument("--host", default="127.0.0.1",
                   help="interface to bind (use 0.0.0.0 inside Docker) (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    p.add_argument("--no-warmup", action="store_true",
                   help="skip fitting the default market at startup")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)

    if not args.no_warmup:
        api.CACHE.get(42, 400, 60)  # first page load is then instant
    server = make_server(args.host, args.port)
    print(f"Serving valuation UI on http://{args.host}:{server.server_port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
