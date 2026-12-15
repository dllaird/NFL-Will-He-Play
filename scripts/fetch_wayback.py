"""Download Wayback Machine copies of team injury-report pages for games that still lack practice days.

    python fetch_wayback.py [per_game]     (per_game = copies to try per missing game, default 2)

Reads the index from wayback_index.py, works out which game each copy shows, and fetches the best copies for
games where either club has fewer than three practice days so far. Cached in data/raw/wayback/pages/<TEAM>/.
Writes data/wayback_plan.csv (what was chosen).
"""
import csv
import datetime as dt
import gzip
import json
import re
import sys
import time
from collections import defaultdict

import pandas as pd
import requests

from nflscrape import DATA, RAW, TEAMS, UA
from reports import sched

PER_GAME = next((int(a) for a in sys.argv[1:] if a.isdigit()), 2)
DELAY = 5.0      # the Wayback Machine allows roughly 15 page loads a minute; stay well under
URLTYPE = {"wc": "WC", "div": "DIV", "conf": "CON", "sb": "SB"}

# team-games that already have three practice days
have = defaultdict(set)
for name in ("article_practice.csv", "wayback_practice.csv"):
    if (DATA / name).exists():
        p = pd.read_csv(DATA / name, dtype=str, keep_default_na=False)
        p = p[(p.season != "") & (p.status != "")]
        for k, d in zip(zip(p.season.astype(int), p.week.astype(int), p.team), p.day):
            have[k].add(d)
complete = {k for k, v in have.items() if len(v) >= 3}


def target(team, ts, url):
    """(game, rank) for one archived copy: the game it most likely shows and how final it is (lower = better)."""
    t = dt.datetime.strptime(ts, "%Y%m%d%H%M%S") - dt.timedelta(hours=5)      # UTC -> US Eastern, roughly
    d = t.date()
    season = d.year if d.month >= 8 else d.year - 1
    m = re.search(r"/week/([a-z]+)-?(\d+)", url.lower())
    games = [g for g in sched[team] if g[1] == season]
    if m and m.group(1) in ("reg", "wc", "div", "conf", "sb"):
        if m.group(1) == "reg":
            g = next((x for x in games if x[3] == "REG" and x[2] == int(m.group(2))), None)
        else:
            g = next((x for x in games if x[3] == URLTYPE[m.group(1)]), None)
        if not g:
            return None
        lead = (g[0] - d).days            # days before the game the copy was taken (negative = after)
        if d >= dt.date(g[1] + 1, 3, 1):
            return None                   # clubs empty the week pages in the off-season
        if lead <= 0:
            return g, 0                   # week page saved on or after game day: final
        return (g, lead) if lead <= 5 else None
    g = next((x for x in sched[team] if 0 <= (x[0] - d).days <= 6), None)
    if not g:
        return None
    return g, (g[0] - d).days + 0.5       # the "current week" page: only final close to the game


plan = defaultdict(list)                  # (season, week, home-or-away pair key) -> [(rank, team, ts, url)]
for domain, team in TEAMS.items():
    f = RAW / "wayback" / "cdx" / f"{team}.json"
    if not f.exists():
        continue
    for ts, url in json.load(open(f)):
        if re.search(r"mobile|index-app|/app$|offseason|pre-|hof-", url.lower()):
            continue
        r = target(team, ts, url)
        if not r:
            continue
        g, rank = r
        if g[1] < 2015 or g[1] > 2025:
            continue
        if (g[1], g[2], team) in complete and (g[1], g[2], g[4]) in complete:
            continue
        plan[(g[1], g[2]) + tuple(sorted((team, g[4])))].append((rank, team, ts, url))

jobs = []
for key, lst in plan.items():
    lst.sort()
    chosen, sites = [], set()
    for rank, team, ts, url in lst:       # best copy from each club's site first, then next best
        if team not in sites and rank <= 2.5:
            chosen.append((rank, team, ts, url)); sites.add(team)
    for item in lst:
        if len(chosen) >= PER_GAME:
            break
        if item not in chosen and item[0] <= 5.5:
            chosen.append(item)
    for rank, team, ts, url in chosen[:PER_GAME]:
        jobs.append((key[0], key[1], team, ts, url, rank))

with open(DATA / "wayback_plan.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["season", "week", "site", "timestamp", "url", "days_before_game"])
    w.writerows(sorted(jobs))
by = defaultdict(int)
for j in jobs:
    by[j[0]] += 1
print(len(plan), "games with a usable copy;", len(jobs), "copies to fetch; by season:", dict(sorted(by.items())), flush=True)


if "--dry" in sys.argv:
    sys.exit()


def get(j):
    """One archived copy, cached. The Wayback Machine refuses connections when asked too fast, so go slowly
    (about 15 a minute) and wait out refusals."""
    season, week, team, ts, url, rank = j
    path = RAW / "wayback" / "pages" / team / f"{ts}.html.gz"
    if path.exists():
        return "cached"
    for attempt in range(6):
        time.sleep(DELAY)
        try:
            r = requests.get(f"https://web.archive.org/web/{ts}id_/{url}", headers=UA, timeout=60)
        except requests.RequestException:
            time.sleep(330)
            continue
        if r.status_code in (200, 404):
            text = r.content.decode("utf-8", "replace") if r.status_code == 200 else ""
            path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(path, "wt", encoding="utf-8") as f:
                f.write(text)
            return r.status_code
        if r.status_code in (429, 503):               # refused: wait a minute, doubling up to 5.5 minutes
            wait = int(r.headers.get("Retry-After", 0) or 0) or min(330, 60 * 2 ** attempt)
            print(time.strftime("%H:%M:%S"), "refused, waiting", wait, "s", flush=True)
            time.sleep(wait)
        else:
            time.sleep(10)
    return "failed"


jobs.sort(key=lambda j: (j[0] < 2016, j[5], j[0], j[1]))      # 2016+ and most final copies first
done = bad = 0
for j in jobs:
    status = get(j)
    done += 1
    bad += status == "failed"
    if done % 25 == 0:
        print(time.strftime("%H:%M"), done, "of", len(jobs), "| failed so far:", bad, flush=True)
print("done", done, "failed", bad, flush=True)
