"""Self-contained Webviz static/tile HTTP server and provider API-key manager."""

from __future__ import annotations

import argparse
import http.client
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import logging
import os
from pathlib import Path
import posixpath
import re
import signal
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .credentials import read_api_key, validate_api_key
from .settings import DASHBOARD_PORT, DEFAULT_MODELS, POLICY_PORT, resolve_model, workspace_root


logger = logging.getLogger(__name__)

API_PATH: str = "/navagent/api-key"
PROFILE_PATH: str = "/navagent/profile"
TRAJECTORY_PATH: str = "/navagent/trajectory"
MAX_BODY_BYTES: int = 4096
DEFAULT_OVERLAY_ROOT: Path = Path(__file__).resolve().parents[1] / "web"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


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
    """Serve Webviz HTML/JS (with optional NavAgent UI overlay) plus offline map/satellite tiles."""

    page_root: str | Path | None = None
    overlay_root: str | Path | None = None
    tiles_dir: str | Path | None = None
    satellite_dir: str | Path | None = None
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".pbf": "application/x-protobuf",
        ".js": "text/javascript",
        ".json": "application/json",
    }

    def _resolved_roots(self) -> tuple[str, str | None, str, str]:
        ws = workspace_root()
        page = os.path.realpath(self.page_root or (ws / "src" / "webviz"))
        overlay = os.path.realpath(self.overlay_root) if self.overlay_root else None
        tiles = os.path.realpath(self.tiles_dir or (ws / "data" / "tiles"))
        satellite = os.path.realpath(self.satellite_dir or (ws / "data" / "geolocalizer" / "labeling" / "tiles"))
        return page, overlay, tiles, satellite

    def translate_path(self, path: str) -> str:
        clean_path = unquote(urlsplit(path).path)
        page, overlay, tiles, satellite = self._resolved_roots()
        if clean_path.startswith("/tiles/"):
            root, rel = tiles, clean_path[len("/tiles/") :]
        elif clean_path.startswith("/satellite/"):
            root, rel = satellite, clean_path[len("/satellite/") :]
        else:
            rel = posixpath.normpath("/" + clean_path).lstrip("/")
            if overlay and rel:
                candidate = os.path.join(overlay, rel)
                if os.path.isfile(candidate):
                    return candidate
            return os.path.join(page, rel)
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


def _find_trajectory_by_hash(trajectories_dir: Path, query_hash: str) -> dict[str, Any] | None:
    """Locate the most recent logged trajectory matching ``query_hash`` on disk."""
    if not trajectories_dir.is_dir():
        return None
    files = sorted(
        trajectories_dir.glob("*.jsonl"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            if query_hash not in line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("query_hash") == query_hash:
                return {
                    "query_hash": query_hash,
                    "provider": record.get("provider"),
                    "model": record.get("model"),
                    "served_model": record.get("served_model"),
                    "cache_hit": record.get("cache_hit", False),
                    "thinking_text": record.get("thinking_text", ""),
                    "motion_text": record.get("motion_text", ""),
                    "agent_trajectory": record.get("agent_trajectory"),
                }
    return None


def _policy_key_configured(policy_port: int, provider: str) -> bool | None:
    """Ask the loopback policy server whether an in-memory or env key is configured."""
    conn = http.client.HTTPConnection("127.0.0.1", policy_port, timeout=2)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            return None
        payload = json.loads(body.decode("utf-8"))
        if isinstance(payload, dict) and payload.get("provider") == provider:
            return bool(payload.get("key_configured"))
        return None
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        conn.close()


def _forward_api_key_in_memory(policy_port: int, provider: str, api_key: str) -> int:
    """Deliver a validated API key to the loopback policy server in RAM (never persisted)."""
    body = json.dumps({"provider": provider, "api_key": api_key}).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", policy_port, timeout=3)
    try:
        conn.request(
            "POST",
            "/api-key",
            body=body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
        )
        response = conn.getresponse()
        response.read()
        return response.status
    finally:
        conn.close()


class DashboardHandler(StaticWebvizHandler):
    """Webviz HTTP handler adding in-memory API-key forwarding and on-demand trajectory lookup."""

    # Safe defaults at import time; main() sets the active profile via make_handler().
    provider: str = "gemini"
    model: str = DEFAULT_MODELS["gemini"]
    policy_port: int = POLICY_PORT
    trajectories_dir: str | Path | None = None

    def credential_request(self) -> bool:
        return getattr(self, "path", "").partition("?")[0].rstrip("/") == API_PATH

    def trajectory_request(self) -> bool:
        return getattr(self, "path", "").partition("?")[0].rstrip("/") == TRAJECTORY_PATH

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
        if (
            self.credential_request()
            or self.trajectory_request()
            or getattr(self, "path", "") == PROFILE_PATH
        ):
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

    def _handle_trajectory_get(self) -> None:
        parsed = urlsplit(self.path)
        query_hash = (parse_qs(parsed.query).get("hash") or [""])[0].strip().lower()
        if not _SHA256_RE.fullmatch(query_hash):
            self.json_reply(400, {"error": "Supply a valid 64-character hex query hash."})
            return
        traj_dir = Path(self.trajectories_dir or (workspace_root() / "data" / "navagent" / "trajectories"))
        found = _find_trajectory_by_hash(traj_dir, query_hash)
        if found is None:
            self.json_reply(404, {"error": "Trajectory not found."})
            return
        self.json_reply(200, found)

    def do_GET(self) -> None:
        if self.path == PROFILE_PATH:
            self.json_reply(200, {"provider": self.provider, "model": self.model})
            return
        if self.trajectory_request():
            self._handle_trajectory_get()
            return
        if not self.credential_request():
            super().do_GET()
            return
        if not self.allow_credentials():
            return
        configured = _policy_key_configured(self.policy_port, self.provider)
        if configured is None:
            try:
                configured = bool(read_api_key(self.provider))
            except ValueError:
                configured = False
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
            validated_key = validate_api_key(payload["api_key"])
        except (ValueError, RecursionError):
            self.json_reply(400, {"error": "Enter a single-line API key without spaces."})
            return
        try:
            upstream_status = _forward_api_key_in_memory(self.policy_port, self.provider, validated_key)
        except (OSError, http.client.HTTPException):
            self.json_reply(503, {"error": "Policy server is unavailable; start it before setting the key."})
            return
        if upstream_status == 409:
            self.json_reply(409, {"error": "The active provider changed. Reload the dashboard."})
            return
        if upstream_status != 200:
            self.json_reply(502, {"error": "Could not apply the API key in memory."})
            return
        self.json_reply(200, {"provider": self.provider, "model": self.model, "configured": True})


def make_handler(
    provider: str,
    model: str,
    *,
    page_root: str | Path | None = None,
    overlay_root: str | Path | None = None,
    tiles_dir: str | Path | None = None,
    satellite_dir: str | Path | None = None,
    trajectories_dir: str | Path | None = None,
    policy_port: int = POLICY_PORT,
) -> type[DashboardHandler]:
    """Create a configured ``DashboardHandler`` subclass without mutating global class state."""

    class ConfiguredDashboardHandler(DashboardHandler):
        pass

    ConfiguredDashboardHandler.provider = provider
    ConfiguredDashboardHandler.model = model
    ConfiguredDashboardHandler.page_root = os.path.realpath(page_root) if page_root else None
    ConfiguredDashboardHandler.overlay_root = os.path.realpath(overlay_root) if overlay_root else None
    ConfiguredDashboardHandler.tiles_dir = os.path.realpath(tiles_dir) if tiles_dir else None
    ConfiguredDashboardHandler.satellite_dir = os.path.realpath(satellite_dir) if satellite_dir else None
    ConfiguredDashboardHandler.trajectories_dir = os.path.realpath(trajectories_dir) if trajectories_dir else None
    ConfiguredDashboardHandler.policy_port = policy_port
    return ConfiguredDashboardHandler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ws = workspace_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DASHBOARD_PORT)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--page-root", default=str(ws / "src" / "webviz"), help="Base Webviz checkout to serve")
    parser.add_argument(
        "--overlay-root",
        default=str(DEFAULT_OVERLAY_ROOT) if DEFAULT_OVERLAY_ROOT.is_dir() else None,
        help="Optional NavAgent Webviz UI overlay directory (overrides matching files in --page-root)",
    )
    parser.add_argument("--tiles-dir", default=str(ws / "data" / "tiles"), help="Offline vector tiles directory")
    parser.add_argument(
        "--satellite-dir",
        default=str(ws / "data" / "geolocalizer" / "labeling" / "tiles"),
        help="Offline satellite imagery tiles directory",
    )
    parser.add_argument(
        "--trajectories-dir",
        default=str(ws / "data" / "navagent" / "trajectories"),
        help="Directory of JSONL trajectory logs served via /navagent/trajectory",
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
        overlay_root=args.overlay_root,
        tiles_dir=args.tiles_dir,
        satellite_dir=args.satellite_dir,
        trajectories_dir=args.trajectories_dir,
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
