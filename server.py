"""Will He Play? NFL - local web app.

    python server.py                 then open http://127.0.0.1:8502

Serves the React page (built into web/dist by `npm install && npm run build`), the board as JSON (/api/board) and
the Modeller tab's files (/api/modeller/index.json and /api/modeller/<TEAM>.json).
A background thread keeps the board current: every 15 minutes it reads each club's injury-report page for the
week again (clubs post one practice report a day, in the afternoon, and Saturday's changes to game statuses),
refreshes scores and rescores (see willheplay/live.py). The page picks up a new board within a few seconds.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from willheplay.live import ET, MODELLER, read_board, read_status, today_et, update

WEB = Path(__file__).resolve().parent / "web" / "dist"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}  # Windows' registry can map .js to text/plain


def next_slot(now: dt.datetime) -> dt.datetime:
    """The next quarter hour after `now`."""
    return now.replace(second=0, microsecond=0) + dt.timedelta(minutes=15 - now.minute % 15)


def updater() -> None:
    """Update now, then at every quarter hour."""
    while True:
        try:
            update()
        except Exception:          # update() records its own errors; never let the thread die
            pass
        time.sleep(max(0.0, (next_slot(dt.datetime.now(ET)) - dt.datetime.now(ET)).total_seconds()))


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/api/board":
            body = {"board": read_board(), "status": read_status(), "today": today_et()}
            return self._send(json.dumps(body, default=str).encode(), "application/json")
        if url.path.startswith("/api/modeller/"):
            f = (MODELLER / url.path.rsplit("/", 1)[1]).resolve()
            if f.parent != MODELLER.resolve() or f.suffix != ".json" or not f.is_file():
                return self._send(b"not found", "text/plain", 404)
            return self._send(f.read_bytes(), "application/json")
        name = "index.html" if url.path in ("", "/") else url.path.lstrip("/")
        f = (WEB / name).resolve()
        if WEB not in f.parents or not f.is_file():
            return self._send(b"not found", "text/plain", 404)
        ctype = TYPES.get(f.suffix) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        self._send(f.read_bytes(), ctype)

    def log_message(self, *args) -> None:  # quiet
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8502)   # 8501 is the NBA site's
    ap.add_argument("--no-update", action="store_true", help="serve the last saved board without fetching")
    a = ap.parse_args()
    if not a.no_update:
        threading.Thread(target=updater, daemon=True, name="will-he-play-nfl-updater").start()
    if not (WEB / "index.html").is_file():
        print("web/dist is missing: run `npm install && npm run build` first (or `npm run dev` for live editing)")
    print(f"Will He Play? NFL -> http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
