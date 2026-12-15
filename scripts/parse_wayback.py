"""Extract daily practice statuses from the cached Wayback Machine copies of team injury-report pages.

    python parse_wayback.py  ->  data/wayback_practice.csv (same columns as article_practice.csv)
                                 data/wayback_pages.csv    (one row per copy: which game it matched)

A copy is only kept when its players fit a game's official end-of-week list (at least 3 names), which also
tells us which week an undated "current week" page was showing.
"""
import csv
import datetime as dt
import json
import re

from nflscrape import DATA, RAW, TEAMS, read_cached
from reports import COLS, parse_page, sched

URLTYPE = {"wc": "WC", "div": "DIV", "conf": "CON", "sb": "SB"}
rows, pages = [], []
for team in TEAMS.values():
    cdx = RAW / "wayback" / "cdx" / f"{team}.json"
    urls = dict(json.load(open(cdx))) if cdx.exists() else {}
    for path in sorted((RAW / "wayback" / "pages" / team).glob("*.html.gz")):
        ts = path.name.split(".")[0]
        url = urls.get(ts, "")
        d = (dt.datetime.strptime(ts, "%Y%m%d%H%M%S") - dt.timedelta(hours=5)).date()
        cands = [g for g in sched[team] if -2 <= (g[0] - d).days <= 7]
        m = re.search(r"/week/([a-z]+)-?(\d+)", url.lower())
        if m and m.group(1) in ("reg", "wc", "div", "conf", "sb"):
            season = d.year if d.month >= 8 else d.year - 1
            cands += [g for g in sched[team] if g[1] == season and
                      ((m.group(1) == "reg" and g[3] == "REG" and g[2] == int(m.group(2))) or
                       (m.group(1) != "reg" and g[3] == URLTYPE[m.group(1)]))]
        r, info = parse_page(read_cached(path), team, d, url=f"https://web.archive.org/web/{ts}/{url}",
                             body_only=False, candidates=cands, min_score=3)
        rows += r
        pages.append({"site": team, "timestamp": ts, "url": url, **info})

with open(DATA / "wayback_practice.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(COLS)
    w.writerows(rows)
with open(DATA / "wayback_pages.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(pages[0]))
    w.writeheader()
    w.writerows(pages)
kinds = {}
for p in pages:
    kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
print(len(pages), "copies parsed:", kinds, "|", len(rows), "status rows")
