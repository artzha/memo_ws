"""Exercise credential settings and self-contained static tile serving over loopback HTTP."""

import http.client
from http.server import ThreadingHTTPServer
import importlib
import json
from pathlib import Path
import stat
import threading

import pytest

from navagent import credentials, dashboard


GEMINI_PROFILE = {"provider": "gemini", "model": dashboard.DEFAULT_MODELS["gemini"]}


@pytest.fixture
def dashboard_http(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_WORKSPACE", str(tmp_path))
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    page, tiles = tmp_path / "webviz", tmp_path / "tiles"
    page.mkdir()
    tiles.mkdir()
    (page / "webviz.html").write_text("dashboard page")
    (tiles / "map.json").write_text("{}")

    class Handler(dashboard.DashboardHandler):
        provider = "gemini"
        model = dashboard.DEFAULT_MODELS[provider]
        page_root = page
        tiles_dir = tiles
        peer = None

        def setup(self):
            super().setup()
            if self.peer:  # Exercise proxy/remote denial on a local test connection.
                self.client_address = (self.peer, self.client_address[1])

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(
            method="GET",
            path=dashboard.API_PATH,
            headers=None,
            body=None,
            host="localhost:25173",
            origin="http://localhost:25173",
        ):
            # Browser-facing port can be an SSH forward, distinct from the listener.
            conn = http.client.HTTPConnection(*server.server_address, timeout=2)
            try:
                conn.putrequest(method, path, skip_host=True)
                fields = [("Host", host)] if host is not None else []
                if origin is not None:
                    fields.append(("Origin", origin))
                if body is not None:
                    fields.extend(
                        [
                            ("Content-Type", "application/json"),
                            ("Content-Length", str(len(body))),
                        ]
                    )
                for name, value in fields + (headers or []):
                    conn.putheader(name, value)
                conn.endheaders(body)
                reply = conn.getresponse()
                return reply.status, reply.headers, reply.read()
            finally:
                conn.close()

        yield request, Handler
        server.shutdown()
        thread.join()


def private_reply(reply, status):
    code, headers, body = reply
    assert code == status
    assert headers["Cache-Control"] == "no-store"
    assert "Access-Control-Allow-Origin" not in headers
    assert headers["Content-Type"] == "application/json"
    return json.loads(body)


def test_import_has_no_env_side_effects(monkeypatch):
    monkeypatch.setenv("NAVAGENT_PROVIDER", "invalid-provider-at-import-time")
    reloaded = importlib.reload(dashboard)
    assert reloaded.DashboardHandler.provider == "gemini"
    handler = reloaded.make_handler("openai", "gpt-6.2-sol")
    assert (handler.provider, handler.model) == ("openai", "gpt-6.2-sol")


def test_local_save_replace_and_environment_lookup(dashboard_http, monkeypatch, capsys):
    request, _ = dashboard_http
    assert private_reply(request(origin=None), 200) == {**GEMINI_PROFILE, "configured": False}
    monkeypatch.setenv("GOOGLE_API_KEY", "google-env-only")
    assert credentials.read_api_key("gemini") == "google-env-only"
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-first")
    assert credentials.read_api_key("gemini") == "gemini-env-first"
    assert private_reply(request(), 200) == {**GEMINI_PROFILE, "configured": True}
    path = credentials.key_path("gemini")
    for key in ("first-local-example", "replacement-local-example"):
        payload = json.dumps({"provider": "gemini", "api_key": key}).encode()
        assert private_reply(request("POST", body=payload), 200) == {**GEMINI_PROFILE, "configured": True}
        assert credentials.read_api_key("gemini") == key
        assert path.read_text().splitlines() == [key]
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert list(path.parent.iterdir()) == [path]
        assert private_reply(request(), 200) == {**GEMINI_PROFILE, "configured": True}
    assert not capsys.readouterr().err


@pytest.mark.parametrize(
    ("host", "origin"),
    [
        ("remote.example:25173", "http://remote.example:25173"),
        ("127.0.0.1:8080", "http://127.0.0.1:8081"),
        ("localhost:8080", "http://127.0.0.1:8080"),
        ("localhost:8080", "https://localhost:8080"),
        ("localhost:8080", "null"),
        ("localhost:8080", None),
        ("untrusted@localhost:8080", "http://untrusted@localhost:8080"),
    ],
)
def test_rejected_origin_or_authority(dashboard_http, host, origin):
    request, _ = dashboard_http
    private_reply(request("POST", host=host, origin=origin, body=b'{"provider":"gemini","api_key":"example"}'), 403)
    assert not credentials.key_path("gemini").exists()


def test_loopback_peer_and_browser_metadata(dashboard_http):
    request, handler = dashboard_http
    assert private_reply(request(host="[::1]:8123", origin="http://[::1]:8123"), 200) == {
        **GEMINI_PROFILE,
        "configured": False,
    }
    private_reply(request(origin="https://other.example"), 403)
    private_reply(request(headers=[("Sec-Fetch-Site", "cross-site")], origin=None), 403)
    private_reply(request(headers=[("Host", "localhost:25173")]), 403)
    private_reply(request(headers=[("Origin", "http://localhost:25173")]), 403)
    handler.peer = "192.0.2.10"
    private_reply(request(headers=[("X-Forwarded-For", "127.0.0.1")]), 403)
    private_reply(request("POST", body=b'{"provider":"gemini","api_key":"example"}'), 403)
    assert not credentials.key_path("gemini").exists()


def test_errors_do_not_echo_key_or_modify_saved_value(dashboard_http, monkeypatch, capsys):
    request, _ = dashboard_http
    credentials.save_api_key("gemini", "original")
    secret = "test-secret-to-keep-private"
    for invalid in (
        b"[]",
        b"null",
        b"{",
        b'{"provider":"gemini","api_key":123}',
        b'{"provider":"gemini","api_key":""}',
        b'{"provider":"gemini","api_key":"bad\\nkey"}',
        b'{"provider":"gemini","api_key":"contains spaces"}',
        json.dumps({secret: "wrong field"}).encode(),
    ):
        private_reply(request("POST", body=invalid), 400)
    private_reply(request("POST", body=b"x" * (dashboard.MAX_BODY_BYTES + 1)), 413)
    private_reply(request("POST", headers=[("Content-Type", "text/plain")]), 415)
    private_reply(request("POST", body=b"{}", headers=[("Transfer-Encoding", "chunked")]), 400)
    private_reply(request("POST", body=b"{}", headers=[("Content-Length", "2")]), 400)
    assert credentials.read_api_key("gemini") == "original"
    assert secret not in str(private_reply(request(path=dashboard.API_PATH + "?key=" + secret), 400))

    def cannot_save(*args):
        raise OSError(secret)

    monkeypatch.setattr(dashboard, "save_api_key", cannot_save)
    assert secret not in str(private_reply(request("POST", body=b'{"provider":"gemini","api_key":"new"}'), 500))
    assert secret not in str(private_reply(request("OPTIONS"), 501))
    assert secret not in capsys.readouterr().err


def test_static_page_tiles_and_cache_headers(dashboard_http):
    request, _ = dashboard_http
    status, headers, page = request(path="/webviz.html")
    assert (status, page, headers["Access-Control-Allow-Origin"]) == (200, b"dashboard page", "*")
    status, headers, tile = request(path="/tiles/map.json")
    assert (status, tile, headers["Cache-Control"]) == (200, b"{}", "max-age=86400")


@pytest.mark.parametrize(("original", "mode"), [("bad key\n", 0o600), ("readable-by-others\n", 0o644)])
def test_dashboard_can_repair_unusable_key(dashboard_http, original, mode, capsys):
    request, _ = dashboard_http
    path = credentials.key_path("gemini")
    path.parent.mkdir(mode=0o700, parents=True)
    path.write_text(original)
    path.chmod(mode)
    assert private_reply(request(), 200) == {**GEMINI_PROFILE, "configured": False}
    assert private_reply(request("POST", body=b'{"provider":"gemini","api_key":"replacement"}'), 200) == {
        **GEMINI_PROFILE,
        "configured": True,
    }
    assert credentials.read_api_key("gemini") == "replacement"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not capsys.readouterr().err


def test_private_file_read_and_failed_atomic_replace(tmp_path, monkeypatch):
    path = tmp_path / "credentials" / "api_key"
    credentials.save_api_key("gemini", "first", path)

    def fail_replace(source, target):
        assert Path(source).read_text() == "second\n" and target == path
        raise OSError("simulated failure")

    monkeypatch.setattr(credentials.os, "replace", fail_replace)
    with pytest.raises(OSError):
        credentials.save_api_key("gemini", "second", path)
    assert list(path.parent.iterdir()) == [path]
    assert credentials.read_api_key("gemini", path) == "first"
    path.chmod(0o644)
    with pytest.raises(PermissionError):
        credentials.read_api_key("gemini", path)
    link = tmp_path / "symlink"
    link.symlink_to(path)
    with pytest.raises(OSError):
        credentials.read_api_key("gemini", link)


def test_provider_scope_and_restart_with_another_provider(dashboard_http):
    request, handler = dashboard_http
    assert private_reply(request(path=dashboard.PROFILE_PATH), 200) == GEMINI_PROFILE
    credentials.save_api_key("gemini", "first-test-key")
    handler.provider, handler.model = "openai", "gpt-test"
    state = {"provider": "openai", "model": "gpt-test"}
    assert private_reply(request(), 200) == {**state, "configured": False}
    private_reply(request("POST", body=b'{"provider":"gemini","api_key":"old-page"}'), 409)
    private_reply(request("POST", body=b'{"api_key":"missing-provider"}'), 400)
    assert not credentials.key_path("openai").exists()
    payload = b'{"provider":"openai","api_key":"second-test-key"}'
    assert private_reply(request("POST", body=payload), 200) == {**state, "configured": True}
    assert credentials.read_api_key("gemini") == "first-test-key"
    assert credentials.read_api_key("openai") == "second-test-key"
    assert credentials.key_path("openai").name == "openai_api_key"


def test_legacy_key_and_environment_fallback_are_scoped(dashboard_http, tmp_path, monkeypatch):
    legacy = tmp_path / "data/gemini_navigation/api_key"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("historical-test-key\n")
    legacy.chmod(0o600)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-test-key")
    assert credentials.read_api_key("openai") == "openai-env-test-key"
    assert credentials.read_api_key("gemini") == "historical-test-key"
    assert credentials.read_api_key("anthropic") is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-env-test-key")
    assert credentials.read_api_key("anthropic") == "anthropic-env-test-key"
    legacy.chmod(0o644)
    with pytest.raises(PermissionError):
        credentials.read_api_key("gemini")
    credentials.save_api_key("gemini", "new-test-key")
    assert credentials.read_api_key("gemini") == "new-test-key"
    assert legacy.read_text() == "historical-test-key\n"


def test_local_memo_profile_has_no_credential(dashboard_http):
    request, handler = dashboard_http
    handler.provider, handler.model = "memo", "installed MEMO checkpoint"
    private_reply(request(), 409)
    private_reply(request("POST", body=b'{"provider":"memo","api_key":"unused"}'), 409)
    with pytest.raises(ValueError):
        credentials.save_api_key("memo", "unused")
    with pytest.raises(ValueError):
        credentials.read_api_key("memo")
    handler.peer = "192.0.2.12"
    assert private_reply(request(path=dashboard.PROFILE_PATH), 200) == {
        "provider": "memo",
        "model": "installed MEMO checkpoint",
    }
