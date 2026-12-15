"""Find candidate injury/practice-report news articles in every team site's news sitemaps.

    python scan_sitemaps.py  ->  data/reference/article_candidates.json   {domain: [[url, title, date], ...]}

New articles are added to the existing list, so rerun it during the season and then run fetch_articles.py.
"""
import json
import re
import time

import requests

from nflscrape import REF, TEAMS, UA

PAT = re.compile(r"injury report|practice report|injury-report|practice-report", re.I)
ITEM = re.compile(r"<loc>([^<]*)</loc>.*?<news:title>(.*?)</news:title>.*?<news:publication_date>([^<]*)<", re.S)


def get(url):
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=60)
            if r.status_code == 200:
                return r.content.decode("utf-8", "replace")
        except requests.RequestException:
            pass
        time.sleep(3)
    return ""


path = REF / "article_candidates.json"
cands = json.load(open(path, encoding="utf-8")) if path.exists() else {}
for domain in TEAMS:
    known = {u for u, _, _ in cands.get(domain, [])}
    index = get(f"https://www.{domain}/sitemap-index.xml")
    found = 0
    for sm in re.findall(r"<loc>([^<]*news-archive[^<]*)</loc>", index):
        for url, title, date in ITEM.findall(get(sm)):
            if PAT.search(url + " " + title) and url not in known:
                cands.setdefault(domain, []).append([url, title, date[:10]])
                known.add(url)
                found += 1
        time.sleep(1)
    print(f"{TEAMS[domain]:4} {len(known)} candidates ({found} new)", flush=True)
json.dump(cands, open(path, "w", encoding="utf-8"))
