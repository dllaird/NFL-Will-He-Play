"""Download every team site's official injury-report page for each week of the current season.

    python fetch_team_pages.py 2026            # REG-1..REG-18 for all 32 teams
    python fetch_team_pages.py 2026 --refresh 15 16   # re-download those weeks (the pages change during the week)

Team sites only serve the current season, so the season argument is just the folder label.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

from nflscrape import RAW, TEAMS, fetch

season = sys.argv[1]
refresh = set(sys.argv[sys.argv.index("--refresh") + 1:]) if "--refresh" in sys.argv else set()
WEEKS = [f"REG-{i}" for i in range(1, 19)] + ["WC-1", "DIV-1", "CONF-1", "SB-1"]


def one_team(domain):
    out = []
    for wk in WEEKS:
        path = RAW / "team_pages" / season / TEAMS[domain] / f"{wk}.html.gz"
        if wk.split("-")[1] in refresh or wk in refresh:
            path.unlink(missing_ok=True)
        status, text = fetch(f"https://www.{domain}/team/injury-report/week/{wk}", path)
        out.append((wk, status, len(text)))
    bad = [(w, s) for w, s, n in out if s not in (200, 404)]
    print(f"{TEAMS[domain]:4} ok={sum(s == 200 for _, s, _ in out)} 404={sum(s == 404 for _, s, _ in out)} "
          f"failed={bad}", flush=True)


with ThreadPoolExecutor(8) as ex:
    list(ex.map(one_team, TEAMS))
