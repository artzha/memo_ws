"""Self-contained Webviz static/tile HTTP server and provider API-key manager."""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import logging
import os
from pathlib import Path
import posixpath
import signal
from typing import Any
from urllib.parse import unquote, urlsplit

from .credentials import read_api_key, save_api_key
from .settings import DASHBOARD_PORT, DEFAULT_MODELS, resolve_model, workspace_root


logger = logging.getLogger(__name__)

API_PATH: str = "/navagent/api-key"
PROFILE_PATH: str = "/navagent/profile"
MAX_BODY_BYTES: int = 4096


def loopback_authority(authority: str) -> bool:
    """Accept a literal loopback address or ``localhost`` with an optional port."""
    try:
        parsed = urlsplit("//" + authority)
        host, port = parsed.hostname, parsed.port
        if not host or "%" in host:
            return False
        if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
            return False
        canonical = f"[{host}]" if ":" in host else host
        if port is not None:
            canonical += f":{port}"
        return canonical == authority.lower()
    except ValueError:
        return False


class StaticWebvizHandler(SimpleHTTPRequestHandler):
    """Serve Webviz HTML/JS alongside offline vector tiles and satellite imagery."""

    page_root: str | Path | None = None
    tiles_dir: str | Path | None = None
    satellite_dir: str | Path | None = None
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".pbf": "application/x-protobuf",
        ".js": "text/javascript",
        ".json": "application/json",
    }

    def _resolved_roots(self) -> tuple[str, str, str]:
        ws = workspace_root()
        page = os.path.realpath(self.page_root or (ws / "src" / "webviz"))
        tiles = os.path.realpath(self.tiles_dir or (ws / "data" / "tiles"))
        satellite = os.path.realpath(self.satellite_dir or (ws / "data" / "geolocalizer" / "labeling" / "tiles"))
        return page, tiles, satellite

    def translate_path(self, path: str) -> str:
        clean_path = unquote(urlsplit(path).path)
        page, tiles, satellite = self._resolved_roots()
        if clean_path.startswith("/tiles/"):
            root, rel = tiles, clean_path[len("/tiles/") :]
        elif clean_path.startswith("/satellite/"):
            root, rel = satellite, clean_path[len("/satellite/") :]
        else:
            root, rel = page, clean_path
        # normpath of a rooted path safely collapses any ".." traversal segments.
        normalized = posixpath.normpath("/" + rel).lstrip("/")
        return os.path.join(root, normalized)

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        if getattr(self, "_response_error", False):
            self.send_header("Cache-Control", "no-store")
        elif self.path.startswith(("/tiles/", "/satellite/")):
            self.send_header("Cache-Control", "max-age=86400")
        super().end_headers()

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        # Missing tiles can appear after a tile build; never cache a 404.
        self._response_error = True
        super().send_error(code, message, explain)

    def log_message(self, format: str, *args: Any) -> None:
        if len(args) > 1 and str(args[1])[:1] in "45":
            super().log_message(format, *args)


class DashboardHandler(StaticWebvizHandler):
    """Webviz HTTP handler adding loopback-only provider API-key management."""

    # Safe defaults at import time; main() sets the active profile via make_handler().
    provider: str = "gemini"
    model: str = DEFAULT_MODELS["gemini"]
    key_file: str | Path | None = None

    def credential_request(self) -> bool:
        return getattr(self, "path", "").partition("?")[0].rstrip("/") == API_PATH

    def local_request(self, *, require_origin: bool = False) -> bool:
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if not ipaddress.ip_address(self.client_address[0]).is_loopback:
            return False
        if len(hosts) != 1 or not loopback_authority(hosts[0]):
            return False
        if self.headers.get_all("Sec-Fetch-Site", []) not in ([], ["same-origin"], ["none"]):
            return False
        # An SSH local port forward can differ from the listener port; compare Origin to Host.
        return origins == ["http://" + hosts[0]] or (not origins and not require_origin)

    def json_reply(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def end_headers(self) -> None:
        if self.credential_request() or getattr(self, "path", "") == PROFILE_PATH:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            SimpleHTTPRequestHandler.end_headers(self)
        else:
            super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress request-line logging so an operator pasting a secret into a URL is never logged.
        return

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        if self.credential_request():
            self.close_connection = True
            self.json_reply(code, {"error": "Unsupported credential request."})
        else:
            super().send_error(code, message, explain)

    def allow_credentials(self) -> bool:
        if not self.local_request(require_origin=self.command == "POST"):
            self.json_reply(403, {"error": "Use the dashboard on localhost to manage the API key."})
            return False
        if self.path != API_PATH:
            self.json_reply(400, {"error": "Use the API-key endpoint without a query string."})
            return False
        if self.provider not in DEFAULT_MODELS:
            self.json_reply(409, {"error": "This provider runs locally without an API key."})
            return False
        return True

    def _parse_content_length(self) -> int | None:
        sizes = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get_all("Transfer-Encoding")
            or len(sizes) != 1
            or not sizes[0].isascii()
            or not sizes[0].isdecimal()
        ):
            self.json_reply(400, {"error": "Supply a single content length."})
            return None
        trimmed = sizes[0].lstrip("0") or "0"
        if len(trimmed) > len(str(MAX_BODY_BYTES)) or int(trimmed) > MAX_BODY_BYTES:
            self.json_reply(413, {"error": "API-key request is too large."})
            return None
        return int(trimmed)

    def _read_json_payload(self, size: int) -> dict[str, Any]:
        body = self.rfile.read(size)
        if len(body) != size:
            raise ValueError("truncated request body")
        payload = json.loads(body.decode("utf-8"))
        if not isinstance(payload, dict) or payload.keys() != {"api_key", "provider"}:
            raise ValueError("unexpected JSON keys")
        return payload

    def do_GET(self) -> None:
        if self.path == PROFILE_PATH:
            self.json_reply(200, {"provider": self.provider, "model": self.model})
            return
        if not self.credential_request():
            super().do_GET()
            return
        if not self.allow_credentials():
            return
        try:
            configured = bool(read_api_key(self.provider, self.key_file))
        except (ValueError, PermissionError):
            # Keep the form available to replace a malformed or overly permissive file.
            configured = False
        except OSError:
            self.json_reply(500, {"error": "Could not read the saved API key."})
            return
        self.json_reply(200, {"provider": self.provider, "model": self.model, "configured": configured})

    def do_HEAD(self) -> None:
        if self.credential_request():
            self.send_error(405)
        else:
            super().do_HEAD()

    def do_POST(self) -> None:
        if not self.credential_request():
            self.send_error(404)
            return
        if not self.allow_credentials():
            return
        if (
            len(self.headers.get_all("Content-Type", [])) != 1
            or self.headers.get_content_type() != "application/json"
        ):
            self.json_reply(415, {"error": "Send a JSON object."})
            return
        size = self._parse_content_length()
        if size is None:
            return
        try:
            payload = self._read_json_payload(size)
            if payload["provider"] != self.provider:
                self.json_reply(409, {"error": "The active provider changed. Reload the dashboard."})
                return
            save_api_key(self.provider, payload["api_key"], self.key_file)
        except (ValueError, RecursionError):
            self.json_reply(400, {"error": "Enter a single-line API key without spaces."})
            return
        except OSError:
            self.json_reply(500, {"error": "Could not save the API key."})
            return
        self.json_reply(200, {"provider": self.provider, "model": self.model, "configured": True})


def make_handler(
    provider: str,
    model: str,
    *,
    page_root: str | Path | None = None,
    tiles_dir: str | Path | None = None,
    satellite_dir: str | Path | None = None,
    key_file: str | Path | None = None,
) -> type[DashboardHandler]:
    """Create a configured ``DashboardHandler`` subclass without mutating global class state."""

    class ConfiguredDashboardHandler(DashboardHandler):
        pass

    ConfiguredDashboardHandler.provider = provider
    ConfiguredDashboardHandler.model = model
    ConfiguredDashboardHandler.page_root = os.path.realpath(page_root) if page_root else None
    ConfiguredDashboardHandler.tiles_dir = os.path.realpath(tiles_dir) if tiles_dir else None
    ConfiguredDashboardHandler.satellite_dir = os.path.realpath(satellite_dir) if satellite_dir else None
    ConfiguredDashboardHandler.key_file = key_file
    return ConfiguredDashboardHandler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ws = workspace_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DASHBOARD_PORT)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--page-root", default=str(ws / "src" / "webviz"), help="Webviz checkout to serve")
    parser.add_argument("--tiles-dir", default=str(ws / "data" / "tiles"), help="Offline vector tiles directory")
    parser.add_argument(
        "--satellite-dir",
        default=str(ws / "data" / "geolocalizer" / "labeling" / "tiles"),
        help="Offline satellite imagery tiles directory",
    )
    parser.add_argument("--provider", help="active provider (overrides NAVAGENT_PROVIDER)")
    parser.add_argument("--model", help="active model ID (overrides NAVAGENT_MODEL)")
    args = parser.parse_args()

    try:
        provider, model = resolve_model(args.provider, args.model)
    except ValueError as exc:
        parser.error(str(exc))

    if not os.path.isdir(args.tiles_dir):
        logger.warning("%s missing; run scripts/build_map_tiles.sh for offline tiles", args.tiles_dir)

    handler = make_handler(
        provider,
        model,
        page_root=args.page_root,
        tiles_dir=args.tiles_dir,
        satellite_dir=args.satellite_dir,
    )
    server = ThreadingHTTPServer((args.bind, args.port), handler)

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)
    logger.info("Serving NavAgent Webviz (%s, %s) at http://%s:%d/webviz.html#robot", provider, model, args.bind, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
