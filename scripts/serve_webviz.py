#!/usr/bin/env python3
"""Serve webviz over HTTP: the page from src/webviz at / and the offline map
tiles and glyphs from data/tiles at /tiles/ (scripts/build_map_tiles.sh).

    scripts/serve_webviz.py [--port 10273] [--bind 0.0.0.0]

Then open http://<robot>:10273/webviz.html#health.
"""
import argparse
import os
import posixpath
import signal
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

WS = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
TILES = os.path.join(WS, "data", "tiles")
PAGE = os.path.join(WS, "src", "webviz")
SATELLITE = os.path.join(WS, "data", "geolocalizer", "labeling", "tiles")


class Handler(SimpleHTTPRequestHandler):
    page_root = PAGE
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".pbf": "application/x-protobuf", ".js": "text/javascript",
                      ".json": "application/json"}

    def translate_path(self, path):
        path = urllib.parse.unquote(urllib.parse.urlsplit(path).path)
        if path.startswith("/tiles/"):
            root, rel = TILES, path[len("/tiles/"):]
        elif path.startswith("/satellite/"):
            root, rel = SATELLITE, path[len("/satellite/"):]
        else:
            root, rel = self.page_root, path
        rel = posixpath.normpath("/" + rel).lstrip("/")  # normpath of an absolute path drops any ".."
        return os.path.join(root, rel)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        if getattr(self, "_response_error", False):
            self.send_header("Cache-Control", "no-store")
        elif self.path.startswith(("/tiles/", "/satellite/")):
            self.send_header("Cache-Control", "max-age=86400")
        super().end_headers()

    def send_error(self, code, message=None, explain=None):
        # Missing tiles can appear after a build; never cache a 404 for a day.
        self._response_error = True
        super().send_error(code, message, explain)

    def log_message(self, fmt, *args):  # only errors; tile requests are noisy
        if len(args) > 1 and str(args[1])[:1] in "45":
            super().log_message(fmt, *args)


def main(handler=Handler):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=10273)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--page-root", default=PAGE, help="Webviz checkout to serve")
    args = ap.parse_args()
    handler.page_root = os.path.realpath(args.page_root)
    if not os.path.isdir(TILES):
        print(f"warning: {TILES} missing; run scripts/build_map_tiles.sh")
    server = ThreadingHTTPServer((args.bind, args.port), handler)

    def _handle_sigterm(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)
    print(f"webviz: http://{args.bind}:{args.port}/webviz.html#health", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
