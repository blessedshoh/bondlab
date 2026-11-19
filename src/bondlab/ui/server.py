"""A stdlib-only local web server for the calculator.

Deliberately small and deliberately local. It binds to the loopback interface, serves
one page and four JSON routes, and holds no state between requests. It exists so a desk
can check a number quickly without writing a script; it is not an API layer and is not
meant to be exposed.

The dependency rule matters here: this package imports only from the standard library
and from :mod:`bondlab`. Adding a web framework would put a runtime dependency behind
the core's back (Invariant 1), and the whole surface is a hundred lines of
:mod:`http.server` anyway.
"""

from __future__ import annotations

import json
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import ClassVar

from bondlab.ui.payloads import PayloadError, as_mapping
from bondlab.ui.service import handle

__all__ = ["serve"]

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8765
_MAX_BODY_BYTES = 1 << 20


def _page() -> bytes:
    """Return the single-page application, read from package data."""
    return (resources.files("bondlab.ui").joinpath("app.html").read_text(encoding="utf-8")).encode(
        "utf-8"
    )


class _Handler(BaseHTTPRequestHandler):
    """Serves the page on GET and dispatches JSON on POST."""

    server_version = "bondlab"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    _SECURITY_HEADERS: ClassVar[dict[str, str]] = {
        # The page is entirely self-contained; nothing may be fetched from anywhere.
        "Content-Security-Policy": (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "img-src data:; connect-src 'self'; form-action 'none'; base-uri 'none'"
        ),
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
    }

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for header, value in self._SECURITY_HEADERS.items():
            self.send_header(header, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: object) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        """Serve the application page; everything else is 404."""
        if self.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, _page(), "text/html; charset=utf-8")
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"no resource at {self.path}"})

    def do_POST(self) -> None:
        """Dispatch ``/api/<route>`` to the service layer."""
        if not self.path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"no resource at {self.path}"})
            return
        route = self.path.removeprefix("/api/").strip("/")

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Content-Length is not an integer"})
            return
        if length > _MAX_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"request body of {length} bytes exceeds {_MAX_BODY_BYTES}"},
            )
            return

        raw = self.rfile.read(length) if length else b"{}"
        try:
            decoded: object = json.loads(raw or b"{}")
        except json.JSONDecodeError as error:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"malformed JSON: {error}"})
            return

        try:
            payload = as_mapping(decoded)
            result = handle(route, payload)
        except (PayloadError, ValueError) as error:
            # A ValueError from the core is an actionable convention or settlement
            # error; surfacing its message verbatim is the whole point of Invariant 7.
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        except ArithmeticError as error:  # pragma: no cover - solver blow-up
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"numerical failure: {error}"})
            return

        self._send_json(HTTPStatus.OK, result)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Suppress per-request logging; the server prints its own one-line banner."""


def serve(
    host: str = _DEFAULT_HOST, port: int = _DEFAULT_PORT, *, open_browser: bool = True
) -> None:
    """Run the calculator on ``host:port`` until interrupted.

    Binds to the loopback interface by default. Passing a routable host exposes an
    unauthenticated calculator to the network, which is why it is not the default.
    """
    server = ThreadingHTTPServer((host, port), _Handler)
    url = f"http://{host}:{port}/"
    print(f"bondlab calculator on {url}  (ctrl-c to stop)")  # noqa: T201
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")  # noqa: T201
    finally:
        server.server_close()
