"""``python -m bondlab.ui`` -- launch the calculator."""

from __future__ import annotations

import argparse

from bondlab.ui.server import serve


def main() -> None:
    """Parse arguments and run the server."""
    parser = argparse.ArgumentParser(
        prog="python -m bondlab.ui", description="Launch the bondlab calculator."
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default loopback)")
    parser.add_argument("--port", type=int, default=8765, help="port (default 8765)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()
    serve(args.host, args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
