"""Serve the NavAgent Webviz dashboard and manage the selected provider's key."""

import ipaddress
import json
from http.server import SimpleHTTPRequestHandler
from urllib.parse import urlsplit

from scripts.serve_webviz import Handler, main as serve_webviz

from .credentials import read_api_key, save_api_key
from .settings import DEFAULT_MODELS, resolve_model


API_PATH = "/navagent/api-key"
PROFILE_PATH = "/navagent/profile"
MAX_BODY_BYTES = 4096


def loopback_authority(authority):
    """Accept a literal loopback address or localhost with an optional port."""
    try:
        url = urlsplit("//" + authority)
        host, port = url.hostname, url.port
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


class DashboardHandler(Handler):
    provider, model = resolve_model()
    key_file = None  # The normal workspace path is resolved by credentials.py.

    def credential_request(self):
        return getattr(self, "path", "").partition("?")[0].rstrip("/") == API_PATH

    def local_request(self, *, require_origin=False):
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if not ipaddress.ip_address(self.client_address[0]).is_loopback:
            return False
        if len(hosts) != 1 or not loopback_authority(hosts[0]):
            return False
        if self.headers.get_all("Sec-Fetch-Site", []) not in ([], ["same-origin"], ["none"]):
            return False
        # An SSH local forward can use a different port from this HTTP listener.
        # Compare the browser's origin to its Host authority including that port.
        return origins == ["http://" + hosts[0]] or (not origins and not require_origin)

    def json_reply(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def end_headers(self):
        if self.credential_request() or getattr(self, "path", "") == PROFILE_PATH:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            SimpleHTTPRequestHandler.end_headers(self)
        else:
            super().end_headers()

    def log_message(self, fmt, *args):
        # The base handler includes the raw request target in its error logs.
        # An operator could accidentally paste a secret into the URL.
        pass

    def send_error(self, code, message=None, explain=None):
        if self.credential_request():
            self.close_connection = True
            self.json_reply(code, {"error": "Unsupported credential request."})
        else:
            super().send_error(code, message, explain)

    def allow_credentials(self):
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

    def do_GET(self):
        if self.path == PROFILE_PATH:
            self.json_reply(200, {"provider": self.provider, "model": self.model})
            return
        if not self.credential_request():
            return super().do_GET()
        if not self.allow_credentials():
            return
        try:
            configured = bool(read_api_key(self.provider, self.key_file))
        except (ValueError, PermissionError):
            # Keep the settings form available to replace a malformed or
            # overly permissive manually-installed file.
            configured = False
        except OSError:
            self.json_reply(500, {"error": "Could not read the saved API key."})
            return
        self.json_reply(200, {"provider": self.provider, "model": self.model, "configured": configured})

    def do_HEAD(self):
        if self.credential_request():
            self.send_error(405)
        else:
            super().do_HEAD()

    def do_POST(self):
        if not self.credential_request():
            self.send_error(404)
            return
        if not self.allow_credentials():
            return
        if (len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"):
            self.json_reply(415, {"error": "Send a JSON object."})
            return
        sizes = self.headers.get_all("Content-Length", [])
        if (self.headers.get_all("Transfer-Encoding") or len(sizes) != 1
                or not sizes[0].isascii() or not sizes[0].isdecimal()):
            self.json_reply(400, {"error": "Supply a single content length."})
            return
        length = sizes[0].lstrip("0") or "0"
        if len(length) > len(str(MAX_BODY_BYTES)) or int(length) > MAX_BODY_BYTES:
            self.json_reply(413, {"error": "API-key request is too large."})
            return
        try:
            size = int(length)
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict) or payload.keys() != {"api_key", "provider"}:
                raise ValueError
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


if __name__ == "__main__":
    serve_webviz(DashboardHandler)
