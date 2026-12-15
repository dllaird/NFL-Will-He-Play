"""Extract daily practice statuses from the downloaded team news articles.

    python parse_articles.py  ->  data/article_practice.csv   one row per article x team x player x day
                                  data/article_tables.csv     one row per article: what was found in it
"""
import csv
import datetime as dt
import json
import re

from nflscrape import DATA, RAW, REF, TEAMS, read_cached, url_key
from reports import COLS, next_game, parse_page

DAY_IN_TITLE = re.compile(r"\b(mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)day\b", re.I)
cands = json.load(open(REF / "article_candidates.json", encoding="utf-8"))
rows, arts = [], []
for domain, lst in cands.items():
    site = TEAMS[domain]
    for url, title, date in lst:
        path = RAW / "articles" / domain / (url_key(url) + ".html.gz")
        if not path.exists():
            continue
        d = dt.date.fromisoformat(date)
        named = DAY_IN_TITLE.search(title)       # "Saints Friday Injury Report": a one-day report
        r, info = parse_page(read_cached(path), site, d, next_game(site, d), url,
                             default_day=named.group(1).lower()[:3] if named else None)
        rows += r
        arts.append({"team": site, "date": date, "url": url, "title": " ".join(title.split()), **info})

with open(DATA / "article_practice.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(COLS)
    w.writerows(rows)
with open(DATA / "article_tables.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(arts[0]))
    w.writeheader()
    w.writerows(arts)
print(len(arts), "articles parsed;", sum(a["kind"] == "day table" for a in arts), "with day tables;",
      sum(a["kind"] == "text list" for a in arts), "with text lists;", len(rows), "status rows")
