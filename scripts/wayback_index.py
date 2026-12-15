"""List the Wayback Machine's copies of each team site's injury-report page (2015 onward).

    python wayback_index.py   ->  data/raw/wayback/cdx/<TEAM>.json   [[timestamp, original url], ...]
"""
import json
import time

import requests

from nflscrape import RAW, TEAMS, UA

OUT = RAW / "wayback" / "cdx"
OUT.mkdir(parents=True, exist_ok=True)
for domain, team in TEAMS.items():
    path = OUT / f"{team}.json"
    if path.exists():
        continue
    rows = None
    for attempt in range(5):
        try:
            r = requests.get("https://web.archive.org/cdx/search/cdx", headers=UA, timeout=180, params={
                "url": f"{domain}/team/injur*", "output": "json", "fl": "timestamp,original",
                "filter": "statuscode:200", "collapse": "digest", "from": "2015", "to": "2026"})
            if r.status_code == 200:
                rows = r.json()[1:] if r.text.strip() else []
                break
            print(team, "HTTP", r.status_code, flush=True)
        except (requests.RequestException, ValueError) as e:
            print(team, repr(e)[:80], flush=True)
        time.sleep(15 * (attempt + 1))
    if rows is None:
        print(team, "FAILED", flush=True)
        continue
    path.write_text(json.dumps(rows))
    print(team, len(rows), "copies", flush=True)
    time.sleep(2)
