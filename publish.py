"""Will He Play? NFL - publish the board as a static site (run by .github/workflows/site.yml).

    python publish.py site                 score this week's board once and write site/board.json
    python publish.py site --watch 320     then keep going for up to 320 minutes, updating every 15 minutes
    add --push                             push the folder to the gh-pages branch after every write

`site` must already hold the built page: web/dist, built with VITE_BOARD_URL=board.json so the page reads that file
instead of asking server.py. board.json is the same JSON server.py serves at /api/board. With --push the folder must
also be a git repository whose `origin` is the GitHub repository; each push replaces the gh-pages branch with one
commit, which GitHub Pages serves. A push is skipped when nothing on the board changed.

--watch stops early when no game this week is live or about to start: the workflow's next scheduled run takes over,
so away from game time all that runs is one short update every half hour.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from server import next_slot
from willheplay.live import ET, MODELLER, read_board, read_status, today_et, update


def log(*a) -> None:
    print(dt.datetime.now(ET).strftime("%I:%M:%S %p"), *a, flush=True)


def write(site: Path) -> dict:
    """Update the board and write site/board.json and site/modeller/. Returns what was written."""
    update()                                          # records its own errors in the status
    body = {"board": read_board(), "status": read_status(), "today": today_et()}
    tmp = site / "board.json.tmp"
    tmp.write_text(json.dumps(body, default=str), encoding="utf-8")
    tmp.replace(site / "board.json")
    if MODELLER.is_dir():                             # the Modeller tab's files
        shutil.rmtree(site / "modeller", ignore_errors=True)
        shutil.copytree(MODELLER, site / "modeller")
    (site / ".nojekyll").touch()                      # tells GitHub Pages to serve the files as they are
    s, b = body["status"], body["board"]
    log(f"board {b.get('label')}: {len(b['games'])} games, {s.get('players', 0)} players, "
        f"report {s.get('latest_report') or 'none'}, {s.get('seconds')}s" if s.get("ok") else
        f"update failed: {s.get('error')}")
    return body


def push(site: Path) -> None:
    """Replace the gh-pages branch with the folder as a single commit (the branch keeps no history)."""
    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(site), *a], check=True, capture_output=True, text=True).stdout.strip()
    try:
        git("add", "-A")
        commit = git("commit-tree", git("write-tree"), "-m", f"Board {dt.datetime.now(ET):%Y-%m-%d %I:%M %p} ET")
        git("push", "--force", "--quiet", "origin", f"{commit}:refs/heads/gh-pages")
        log("pushed", commit[:7])
    except subprocess.CalledProcessError as e:        # the next update pushes again
        log("push failed:", (e.stderr or "").strip()[-300:])


def game_time(board: dict, now: dt.datetime) -> bool:
    """A game is live, or one kicks off within the next five hours (scores and late status changes to follow)."""
    for g in board["games"]:
        if g["state"] == "live":
            return True
        if g["state"] == "scheduled" and g.get("tip_utc"):
            k = dt.datetime.fromisoformat(g["tip_utc"])
            if now <= k <= now + dt.timedelta(hours=5):
                return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("site", type=Path, help="folder holding the built page")
    ap.add_argument("--watch", type=float, default=0, metavar="MINUTES", help="keep updating for this long")
    ap.add_argument("--push", action="store_true", help="push the folder to the gh-pages branch after every update")
    a = ap.parse_args()
    if not (a.site / "index.html").is_file():
        sys.exit(f"{a.site}/index.html is missing: build the page and copy web/dist there first")
    stop = dt.datetime.now(ET) + dt.timedelta(minutes=a.watch)
    last = None
    while True:
        body = write(a.site)
        # the board without its timestamps: push only when something a visitor sees has changed
        seen = json.dumps({k: v for k, v in body["board"].items() if k not in ("updated_et",)}, sort_keys=True)
        if a.push and seen != last:
            push(a.site)
        last = seen
        now = dt.datetime.now(ET)
        slot = next_slot(now)
        if slot >= stop:
            break
        if not game_time(body["board"], now):
            log("no game under way or about to start: stopping until the next scheduled run")
            break
        time.sleep(max(0.0, (slot - dt.datetime.now(ET)).total_seconds()))
    sys.exit(0 if body["status"].get("ok") else 1)


if __name__ == "__main__":
    main()
