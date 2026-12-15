"""Parse the cached team-site injury-report pages into one CSV of official daily practice statuses.

    python parse_team_pages.py 2026   ->  data/official_practice_2026.csv

One row per (site, week, club, player). Each game appears on both clubs' sites; `source_team` says whose site
the row came from, and `own_site` marks the copy from the player's own club.
"""
import csv
import re
import sys

from nflscrape import DATA, NICK, RAW, clean, extract, read_cached

season = sys.argv[1]
DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
rows, notes = [], []
for path in sorted((RAW / "team_pages" / season).glob("*/*.html.gz")):
    site, week = path.parent.name, path.name.split(".")[0]
    page = read_cached(path)
    sel = re.search(r'<option value="/team/injury-report/week/([A-Za-z]+-\d+)" selected', page)
    if not sel or sel.group(1).upper() != week:
        notes.append((site, week, "page shows " + (sel.group(1) if sel else "no week")))
        continue
    parts = page.split("nfl-o-injury-report__container")[1:]
    if not parts:
        notes.append((site, week, "no report (bye or not yet posted)"))
    for part in parts:
        name = re.search(r'__club-name">([^<]*)<', part)
        team = NICK.get(clean(name.group(1)).split()[-1].lower()) if name else None
        tables = extract(part).tables
        if not team or not tables:
            if name:
                notes.append((site, week, f"container without table/team: {name.group(1)}"))
            continue
        t = tables[0]
        head = [h.lower() for h in t["rows"][0]]
        daycols = [(i, h[:3]) for i, h in enumerate(head) if h[:3] in DAYS]
        if head[:3] != ["player", "position", "injury"] or "game status" not in head:
            notes.append((site, week, f"unexpected header {head}"))
            continue
        for r, hr in zip(t["rows"][1:], t["hrefs"][1:]):
            if len(r) != len(head):
                continue
            d = dict.fromkeys(DAYS, "")
            for i, day in daycols:
                d[day] = r[i]
            slug = (re.search(r"players-roster/([^/]+)", hr[0]) or [None, ""])[1]
            rows.append([season, week, team, clean(name.group(1)) if name else "", site, int(site == team),
                         r[0], slug, r[1], r[2]] + [d[x] for x in DAYS] +
                        ["/".join(day for _, day in daycols), r[head.index("game status")]])
out = DATA / f"official_practice_{season}.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["season", "week", "team", "club_name", "source_team", "own_site", "player", "player_slug",
                "position", "injury"] + DAYS + ["report_days", "game_status"])
    w.writerows(rows)
print(len(rows), "rows ->", out)
import collections
c = collections.Counter(n[2].split(" (")[0][:40] for n in notes)
print("skipped pages:", dict(c))
for n in notes:
    if "unexpected" in n[2] or "container" in n[2]:
        print("  ", n)
