"""Loopback policy endpoint for memo_deployment's unmodified PolicyClient."""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from memo_deployment.data_utils import model_info
from memo_deployment.edgellm_server import decode_request

from .runtime import APIKeyUnavailable, NavAgentRuntime
from .settings import resolve_model


class PolicyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, runtime, port=8003):
        self.runtime = runtime
        self.planning = threading.Lock()
        super().__init__(("127.0.0.1", port), PolicyHandler)


class PolicyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def reply(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            self.reply(404, {"error": "unknown endpoint"})
            return
        policy = self.server.runtime
        self.reply(200, {**model_info(policy), "ok": True, "provider": policy.provider, "model": policy.model,
                         "key_configured": policy.key_configured,
                         "vlm_backend": policy.provider, "action_horizon": policy.action_horizon,
                         "demo": None, "demo_codes": [], "memory_enabled": False})

    def do_POST(self):
        if self.path != "/plan":
            self.close_connection = True
            self.reply(404, {"error": "unknown endpoint"})
            return
        started = time.perf_counter()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            # The four uncompressed RGB frames occupy 1.28 MB.
            if not 4 <= size <= 2 * 1024 * 1024:
                raise ValueError("invalid MEMO policy request length")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("truncated MEMO policy request")
            header_size = int.from_bytes(body[:4], byteorder="little")
            if not 0 < header_size <= len(body) - 4:
                raise ValueError("invalid MEMO policy header length")
            header = json.loads(body[4:4 + header_size])
            shape = header["shape"]
            policy = self.server.runtime
            if (not isinstance(shape, list) or len(shape) != 4 or any(type(n) is not int for n in shape)
                    or not 1 <= shape[0] <= policy.max_views or shape[1:] != [*policy.image_resolution, 3]):
                raise ValueError("invalid RGB view shape for this policy")
            views, task, goal, past, demo, states = decode_request(body)
        except (ValueError, KeyError, TypeError, OverflowError):
            self.close_connection = True
            self.reply(400, {"error": "Invalid MEMO policy request"})
            return
        if not self.server.planning.acquire(blocking=False):
            self.reply(409, {"error": "a planning request is already in flight"})
            return
        try:
            waypoints, timing = self.server.runtime.plan(
                views, task, goal, past, demo=demo, frame_states=states)
        except APIKeyUnavailable:
            self.reply(503, {"error": f"Configure the {self.server.runtime.provider} API key in the robot dashboard"})
            return
        except ValueError:
            self.reply(422, {"error": "NavAgent observation or model response failed validation"})
            return
        except Exception as exc:
            # The runtime's provider errors carry status codes, never credentials.
            self.log_error("policy request failed (%s)", type(exc).__name__)
            self.reply(502, {"error": f"NavAgent planning failed ({type(exc).__name__})"})
            return
        finally:
            self.server.planning.release()
        timing = {**timing, "server_ms": (time.perf_counter() - started) * 1000}
        self.reply(200, {"waypoints": waypoints.tolist(), "timing": timing})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--timeout", type=float, default=5.0, help="planning deadline in seconds")
    parser.add_argument("--provider", help="hosted provider (overrides NAVAGENT_PROVIDER)")
    parser.add_argument("--model", help="provider model ID (overrides NAVAGENT_MODEL)")
    args = parser.parse_args()
    try:
        provider, model = resolve_model(args.provider, args.model)
        if provider == "memo":
            parser.error("Start the native MEMO checkpoint with navagent/run.sh policy")
        runtime = NavAgentRuntime(provider=provider, model=model, timeout_s=args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    with PolicyServer(runtime, args.port) as server:
        print(f"Serving NavAgent ({provider}, {model}) at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
