"""Exercise in-memory credential handling, overlay serving, and trajectory lookup over loopback HTTP."""

import http.client
from http.server import ThreadingHTTPServer
import importlib
import json
import threading

import httpx
import pytest

from navagent import credentials, dashboard
from navagent.runtime import NavAgentRuntime
from navagent.server import PolicyServer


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

    runtime = NavAgentRuntime(
        provider="gemini",
        model=dashboard.DEFAULT_MODELS["gemini"],
        api_key=None,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
    )
    policy_server = PolicyServer(runtime, port=0, log_path=None)
    policy_thread = threading.Thread(
        target=policy_server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    policy_thread.start()

    class Handler(dashboard.DashboardHandler):
        provider = "gemini"
        model = dashboard.DEFAULT_MODELS[provider]
        page_root = page
        tiles_dir = tiles
        policy_port = policy_server.server_port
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

        try:
            yield request, Handler, runtime
        finally:
            server.shutdown()
            thread.join()
            policy_server.shutdown()
            policy_server.server_close()
            policy_thread.join(timeout=2)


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


def test_in_memory_key_update_never_writes_to_disk(dashboard_http, tmp_path, monkeypatch, capsys):
    request, _, runtime = dashboard_http
    assert private_reply(request(origin=None), 200) == {**GEMINI_PROFILE, "configured": False}
    monkeypatch.setenv("GOOGLE_API_KEY", "google-env-only")
    assert credentials.read_api_key("gemini") == "google-env-only"
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-first")
    assert credentials.read_api_key("gemini") == "gemini-env-first"
    assert private_reply(request(), 200) == {**GEMINI_PROFILE, "configured": True}

    for key in ("first-memory-key", "replacement-memory-key"):
        payload = json.dumps({"provider": "gemini", "api_key": key}).encode()
        assert private_reply(request("POST", body=payload), 200) == {**GEMINI_PROFILE, "configured": True}
        assert runtime._current_key() == key
        assert private_reply(request(), 200) == {**GEMINI_PROFILE, "configured": True}

    # Verify zero credential files were written anywhere under tmp_path/data and no key leaked to stderr.
    assert not list((tmp_path / "data").rglob("*")) if (tmp_path / "data").exists() else True
    stderr = capsys.readouterr().err
    for secret in ("google-env-only", "gemini-env-first", "first-memory-key", "replacement-memory-key"):
        assert secret not in stderr
    assert "/api-key" not in stderr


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
    request, _, runtime = dashboard_http
    private_reply(request("POST", host=host, origin=origin, body=b'{"provider":"gemini","api_key":"example"}'), 403)
    assert not runtime.key_configured


def test_loopback_peer_and_browser_metadata(dashboard_http):
    request, handler, runtime = dashboard_http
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
    assert not runtime.key_configured


def test_errors_do_not_echo_key_or_modify_memory_value(dashboard_http, monkeypatch, capsys):
    request, _, runtime = dashboard_http
    runtime.set_api_key("original-memory-key")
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
    assert runtime._current_key() == "original-memory-key"
    assert secret not in str(private_reply(request(path=dashboard.API_PATH + "?key=" + secret), 400))

    def cannot_forward(*args):
        raise OSError(secret)

    monkeypatch.setattr(dashboard, "_forward_api_key_in_memory", cannot_forward)
    assert secret not in str(private_reply(request("POST", body=b'{"provider":"gemini","api_key":"new"}'), 503))
    assert secret not in str(private_reply(request("OPTIONS"), 501))
    assert secret not in capsys.readouterr().err


def test_static_page_tiles_and_cache_headers(dashboard_http, tmp_path):
    request, handler, _ = dashboard_http
    status, headers, page = request(path="/webviz.html")
    assert (status, page, headers["Access-Control-Allow-Origin"]) == (200, b"dashboard page", "*")
    status, headers, tile = request(path="/tiles/map.json")
    assert (status, tile, headers["Cache-Control"]) == (200, b"{}", "max-age=86400")

    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "webviz.html").write_text("navagent enhanced dashboard")
    handler.overlay_root = overlay
    status, _, page = request(path="/webviz.html")
    assert (status, page) == (200, b"navagent enhanced dashboard")


def test_trajectory_lookup_endpoint(dashboard_http, tmp_path):
    request, _, _ = dashboard_http
    traj_dir = tmp_path / "data" / "navagent" / "trajectories"
    traj_dir.mkdir(parents=True)
    qhash = "a" * 64
    record = {
        "query_hash": qhash,
        "provider": "gemini",
        "model": "gemini-4-hydrogen",
        "thinking_text": "clear path",
        "motion_text": "step: 16 poses",
        "agent_trajectory": {"provider": "gemini", "model": "gemini-4-hydrogen", "turns": [{"turn": 1}]},
    }
    (traj_dir / "20261129_gemini.jsonl").write_text(json.dumps(record) + "\n")

    private_reply(request(path=dashboard.TRAJECTORY_PATH + "?hash=not-a-hash"), 400)
    private_reply(request(path=dashboard.TRAJECTORY_PATH + "?hash=" + ("b" * 64)), 404)
    found = private_reply(request(path=dashboard.TRAJECTORY_PATH + "?hash=" + qhash), 200)
    assert found["query_hash"] == qhash
    assert found["thinking_text"] == "clear path"
    assert found["agent_trajectory"]["turns"] == [{"turn": 1}]


def test_provider_scope_and_env_isolation(dashboard_http, monkeypatch):
    request, handler, runtime = dashboard_http
    assert private_reply(request(path=dashboard.PROFILE_PATH), 200) == GEMINI_PROFILE
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-test-key")
    assert credentials.read_api_key("openai") == "openai-env-test-key"
    assert credentials.read_api_key("gemini") == "gemini-env-test-key"
    assert credentials.read_api_key("anthropic") is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-env-test-key")
    assert credentials.read_api_key("anthropic") == "anthropic-env-test-key"

    handler.provider, handler.model = "openai", "gpt-test"
    runtime.provider = "openai"
    private_reply(request("POST", body=b'{"provider":"gemini","api_key":"old-page"}'), 409)
    private_reply(request("POST", body=b'{"api_key":"missing-provider"}'), 400)
    payload = b'{"provider":"openai","api_key":"second-test-key"}'
    assert private_reply(request("POST", body=payload), 200) == {
        "provider": "openai",
        "model": "gpt-test",
        "configured": True,
    }
    assert runtime._current_key() == "second-test-key"


def test_local_memo_profile_has_no_credential(dashboard_http):
    request, handler, _ = dashboard_http
    handler.provider, handler.model = "memo", "installed MEMO checkpoint"
    private_reply(request(), 409)
    private_reply(request("POST", body=b'{"provider":"memo","api_key":"unused"}'), 409)
    with pytest.raises(ValueError):
        credentials.read_api_key("memo")
    handler.peer = "192.0.2.12"
    assert private_reply(request(path=dashboard.PROFILE_PATH), 200) == {
        "provider": "memo",
        "model": "installed MEMO checkpoint",
    }
