"""Shared helpers for the NFL practice-report pull: polite cached fetching and HTML table extraction.

Everything is cached under data/raw so a rerun never downloads the same page twice.
"""
import gzip
import hashlib
import html
import re
import threading
import time
from html.parser import HTMLParser
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent  # the project folder
DATA = ROOT / "data"
RAW = DATA / "raw"              # cached web pages
REF = DATA / "reference"        # nflverse files and the candidate article list
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0 Safari/537.36"}

# site domain -> nflverse team abbreviation
TEAMS = {
    "azcardinals.com": "ARI", "atlantafalcons.com": "ATL", "baltimoreravens.com": "BAL", "buffalobills.com": "BUF",
    "panthers.com": "CAR", "chicagobears.com": "CHI", "bengals.com": "CIN", "clevelandbrowns.com": "CLE",
    "dallascowboys.com": "DAL", "denverbroncos.com": "DEN", "detroitlions.com": "DET", "packers.com": "GB",
    "houstontexans.com": "HOU", "colts.com": "IND", "jaguars.com": "JAX", "chiefs.com": "KC",
    "raiders.com": "LV", "chargers.com": "LAC", "therams.com": "LA", "miamidolphins.com": "MIA",
    "vikings.com": "MIN", "patriots.com": "NE", "neworleanssaints.com": "NO", "giants.com": "NYG",
    "newyorkjets.com": "NYJ", "philadelphiaeagles.com": "PHI", "steelers.com": "PIT", "49ers.com": "SF",
    "seahawks.com": "SEA", "buccaneers.com": "TB", "tennesseetitans.com": "TEN", "commanders.com": "WAS",
}

# club nickname (last word of the full name) -> abbreviation
NICK = {"cardinals": "ARI", "falcons": "ATL", "ravens": "BAL", "bills": "BUF", "panthers": "CAR", "bears": "CHI",
        "bengals": "CIN", "browns": "CLE", "cowboys": "DAL", "broncos": "DEN", "lions": "DET", "packers": "GB",
        "texans": "HOU", "colts": "IND", "jaguars": "JAX", "chiefs": "KC", "raiders": "LV", "chargers": "LAC",
        "rams": "LA", "dolphins": "MIA", "vikings": "MIN", "patriots": "NE", "saints": "NO", "giants": "NYG",
        "jets": "NYJ", "eagles": "PHI", "steelers": "PIT", "49ers": "SF", "seahawks": "SEA", "buccaneers": "TB",
        "titans": "TEN", "commanders": "WAS", "redskins": "WAS", "football team": "WAS", "bucs": "TB",
        "niners": "SF"}

_locks = {}
_last = {}
_guard = threading.Lock()


def _throttle(domain, delay):
    with _guard:
        lock = _locks.setdefault(domain, threading.Lock())
    with lock:
        wait = _last.get(domain, 0) + delay - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[domain] = time.time()


def cache_path(kind, domain, key):
    return RAW / kind / domain / (key + ".html.gz")


def read_cached(path):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        return f.read()


def fetch(url, path, delay=1.0, tries=4):
    """Return (status, text). Uses the on-disk copy when there is one. 404s are cached as empty files."""
    if path.exists():
        text = read_cached(path)
        return (200 if text else 404), text
    domain = re.sub(r"^https?://(www\.)?", "", url).split("/")[0]
    err = None
    for attempt in range(tries):
        _throttle(domain, delay)
        try:
            r = requests.get(url, headers=UA, timeout=45)
        except requests.RequestException as e:
            err = repr(e)
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 200 or r.status_code == 404:
            text = r.content.decode("utf-8", "replace") if r.status_code == 200 else ""
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                f.write(text)
            tmp.replace(path)
            return r.status_code, text
        err = f"HTTP {r.status_code}"
        time.sleep(10 * (attempt + 1) if r.status_code in (403, 429, 503) else 3)
    return err, ""


def url_key(url):
    slug = re.sub(r"[^a-zA-Z0-9-]", "_", url.rstrip("/").split("/")[-1])[:80]
    return slug + "_" + hashlib.md5(url.encode()).hexdigest()[:8]


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(s).replace("\xa0", " ")).strip()


class TableExtractor(HTMLParser):
    """Pull every <table> out of a page as rows of cell text, plus the text just before each table.

    tables: list of {"pre": text before the table (last 400 chars), "rows": [[cell, ...], ...],
                     "hrefs": [[first link in cell or "", ...], ...]}
    text:   the page's visible text with tables removed (for prose parsing)
    """

    SKIP = {"script", "style", "noscript", "svg", "figcaption"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self.stack = []      # open tables
        self.cell = None     # current cell text parts
        self.cell_href = ""
        self.skip = 0
        self.out = []        # text outside tables
        self.mark = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
            return
        if tag == "table":
            pre = clean(" ".join(self.out))[-400:]
            # pre_new: only the text that appeared since the previous table (empty if the tables are adjacent)
            t = {"pre": pre, "pre_new": clean(" ".join(self.out[self.mark:]))[-300:], "rows": [], "hrefs": []}
            self.mark = len(self.out)
            self.tables.append(t)
            self.stack.append(t)
        elif tag == "tr" and self.stack:
            self.stack[-1]["rows"].append([])
            self.stack[-1]["hrefs"].append([])
        elif tag in ("td", "th") and self.stack:
            if not self.stack[-1]["rows"]:
                self.stack[-1]["rows"].append([])
                self.stack[-1]["hrefs"].append([])
            self._close_cell()
            self.cell = []
            self.cell_href = ""
        elif tag == "a" and self.cell is not None and not self.cell_href:
            self.cell_href = dict(attrs).get("href") or ""
        elif tag in ("br", "p", "div", "li", "h1", "h2", "h3", "h4", "h5") :
            (self.cell if self.cell is not None else self.out).append("\n" if self.cell is None else " ")

    def _close_cell(self):
        if self.cell is not None and self.stack:
            self.stack[-1]["rows"][-1].append(clean(" ".join(self.cell)))
            self.stack[-1]["hrefs"][-1].append(self.cell_href)
        self.cell = None

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in ("td", "th"):
            self._close_cell()
        elif tag == "tr":
            self._close_cell()
        elif tag == "table" and self.stack:
            self._close_cell()
            self.stack.pop()
        elif tag in ("p", "div", "li", "h1", "h2", "h3", "h4", "h5") and self.cell is None:
            self.out.append("\n")

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif not self.stack:
            self.out.append(data)

    @property
    def text(self):
        lines = [clean(x) for x in "".join(self.out).split("\n")]
        return "\n".join(x for x in lines if x)


def extract(page):
    p = TableExtractor()
    try:
        p.feed(page)
        p.close()
    except Exception:
        pass
    return p
