"""Download every candidate injury/practice-report news article found in the team sitemaps.

Candidates come from data/reference/article_candidates.json ({domain: [[url, title, date], ...]}),
built by scan_sitemaps.py.
Pages are cached in raw/articles/<domain>/, so this is resumable; articles_index.csv records what was fetched.
"""
import csv
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from nflscrape import DATA, RAW, REF, TEAMS, fetch, url_key

cands = json.load(open(REF / "article_candidates.json", encoding="utf-8"))
rows, lock = [], threading.Lock()


def one_team(domain):
    ok = bad = 0
    for url, title, date in cands.get(domain, []):
        key = url_key(url)
        status, text = fetch(url, RAW / "articles" / domain / (key + ".html.gz"))
        ok += status == 200
        bad += status != 200
        with lock:
            rows.append([TEAMS[domain], domain, date, url, " ".join(title.split()), key, status, len(text)])
    print(f"{TEAMS[domain]:4} fetched={ok} failed={bad}", flush=True)


with ThreadPoolExecutor(8) as ex:
    list(ex.map(one_team, TEAMS))
rows.sort()
with open(DATA / "articles_index.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["team", "domain", "date", "url", "title", "key", "status", "chars"])
    w.writerows(rows)
print("done", len(rows), "articles;", sum(r[6] == 200 for r in rows), "ok")
