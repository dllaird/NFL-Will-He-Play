"""Live board: this week's practice reports, scored for every player listed Questionable or Doubtful.

update() does, for the current week (the week of the next game not yet played, so Tuesday rolls over to the
coming week):
  1. nflverse files: schedule, player table, official injury lists and snap counts (cached, refreshed every few
     hours; past seasons once)
  2. every club's injury-report page for the week (the club's own site: each practice day's status and the game
     status, the same pages the training data's 2026 season came from)
  3. the history: models/history_weeks.csv.gz (built from the training data) plus the official lists of any week
     played since, with whether each player played (snap counts)
  4. the model's inputs for this week's listings (willheplay/features.py, as in training) and every model's chance
  5. live scores from ESPN; data/live/board.json for the page (server.py / publish.py)

Who is on the board: everyone on a club's practice report this week, with each model's chance he plays.
  - before the club's game statuses are out, the chance comes from the models for that point in the week (after
    its first or its second practice report), from his practice days so far and everything else known
  - after, players listed Questionable or Doubtful are scored by the game-status models; players ruled Out go to
    the top of their club, marked ruled out, and players given no game status (expected to play) to the bottom
After the game each player shows whether he played (nflverse snap counts, usually the next day).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from .features import FIX, KEY, POS, norm, table
from . import modeller
from .model import ARCHS, BOARD_STAGES, DEFAULT, MODELS, available, explain, load, load_meta, predict, stage_view
from .teams import CLUBS, ESPN, FROM_ESPN, NICK

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data" / "live"
NFLVERSE = LIVE / "nflverse"
STATUS_FILE = LIVE / "update_status.json"
BOARD_FILE = LIVE / "board.json"
MODELLER = LIVE / "modeller"          # the Modeller tab's files: index.json, and <TEAM>.json with the chances
LOG_FILE = LIVE / "status_log.csv"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0 Safari/537.36"}
_lock = threading.Lock()
_http = requests.Session()
_http.headers.update(UA)
DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
FIRST_SEASON = 2015                                   # history inputs reach back to here


def now_et() -> dt.datetime:
    return dt.datetime.now(ET)


def today_et() -> str:
    return now_et().date().isoformat()


# ------------------------------------------------------------------ status file
def read_status() -> dict:
    try:
        return json.loads(STATUS_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _write_status(**kw) -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    s = read_status()
    s.update(kw)
    _write(STATUS_FILE, json.dumps(s, indent=1))


def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


# ------------------------------------------------------------------ nflverse files
NFLVERSE_URL = {
    "games": "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
    "players": "https://github.com/nflverse/nflverse-data/releases/download/players/players.csv",
    "injuries": "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.csv",
    "snap_counts": "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{season}.csv",
}


def _nflverse(kind: str, max_age_h: float | None, season: int | None = None, refresh: bool = True) -> Path | None:
    """Path of a cached nflverse file, downloaded again once older than max_age_h (None: never). If a download
    fails the old copy is used. None if the file does not exist (a season nflverse has nothing for yet)."""
    name = kind if season is None else f"{kind}_{season}"
    p = NFLVERSE / f"{name}.csv"
    if p.exists() and (not refresh or max_age_h is None or time.time() - p.stat().st_mtime < max_age_h * 3600):
        return p
    try:
        r = _http.get(NFLVERSE_URL[kind].format(season=season), timeout=120)
        if r.status_code == 404:
            return p if p.exists() else None
        r.raise_for_status()
    except requests.RequestException:
        if p.exists():
            return p
        raise
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(r.content)
    tmp.replace(p)
    return p


def _reference(season: int, refresh: bool) -> dict:
    """The nflverse tables the inputs are built from (features.table's `ref`)."""
    seasons = range(FIRST_SEASON, season + 1)
    past = lambda s: None if s < season else 3        # past seasons never change; this one: every 3 hours
    inj = [_nflverse("injuries", past(s), s, refresh) for s in seasons]
    snaps = [_nflverse("snap_counts", past(s), s, refresh) for s in seasons]
    return {
        "games": pd.read_csv(_nflverse("games", 3, refresh=refresh)),
        "players": pd.read_csv(_nflverse("players", 24, refresh=refresh), dtype=str, keep_default_na=False),
        "snap_counts": pd.concat([pd.read_csv(p) for p in snaps if p]),
        "injuries": pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in inj if p]),
    }


def _schedule(games: pd.DataFrame) -> pd.DataFrame:
    g = games.copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(FIX)
    t = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"), errors="coerce")
    g["kickoff_utc"] = t.dt.tz_localize(ET, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    return g


def current_week(games: pd.DataFrame, today: str) -> tuple[int, int, str]:
    """(season, week, game_type) of the next game day on or after today; after the season, the last week."""
    ahead = games[games.gameday >= today].sort_values("gameday")
    r = (ahead if len(ahead) else games.sort_values("gameday").tail(1)).iloc[0]
    return int(r.season), int(r.week), r.game_type


def page_week(week: int, game_type: str) -> str:
    """The week's name in the club sites' injury-report addresses."""
    return {"WC": "WC-1", "DIV": "DIV-1", "CON": "CONF-1", "SB": "SB-1"}.get(game_type, f"REG-{week}")


# ------------------------------------------------------------------ club injury-report pages
class _Tables(HTMLParser):
    """Rows of cell text (and each cell's first link) of every <table> in a piece of a page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self.cell, self.href = [], None, ""

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append({"rows": [], "hrefs": []})
        elif tag == "tr" and self.tables:
            self.tables[-1]["rows"].append([])
            self.tables[-1]["hrefs"].append([])
        elif tag in ("td", "th") and self.tables and self.tables[-1]["rows"]:
            self._close()
            self.cell, self.href = [], ""
        elif tag == "a" and self.cell is not None and not self.href:
            self.href = dict(attrs).get("href") or ""

    def _close(self):
        if self.cell is not None:
            self.tables[-1]["rows"][-1].append(re.sub(r"\s+", " ", unescape(" ".join(self.cell))).strip())
            self.tables[-1]["hrefs"][-1].append(self.href)
        self.cell = None

    def handle_endtag(self, tag):
        if tag in ("td", "th", "tr", "table") and self.tables:
            self._close()

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def _parse_page(page: str, week: str) -> list[dict]:
    """Each club's report on one club site's page (a page shows both clubs of the game)."""
    sel = re.search(r'<option value="/team/injury-report/week/([A-Za-z]+-\d+)" selected', page)
    if not sel or sel.group(1).upper() != week:
        return []                                     # the site shows another week (this one not posted yet)
    out = []
    for part in page.split("nfl-o-injury-report__container")[1:]:
        name = re.search(r'__club-name">([^<]*)<', part)
        team = NICK.get(unescape(name.group(1)).strip().split()[-1].lower()) if name else None
        p = _Tables()
        try:
            p.feed(part)
        except Exception:
            continue
        if not team or not p.tables or not p.tables[0]["rows"]:
            continue
        t = p.tables[0]
        head = [h.lower() for h in t["rows"][0]]
        if head[:3] != ["player", "position", "injury"] or "game status" not in head:
            continue
        days = [(i, h[:3]) for i, h in enumerate(head) if h[:3] in DAYS]
        for r, hr in zip(t["rows"][1:], t["hrefs"][1:]):
            if len(r) != len(head) or not r[0]:
                continue
            gs = r[head.index("game status")].upper()
            out.append({"team": team, "player": r[0], "position": r[1], "injury": r[2],
                        "slug": (re.search(r"players-roster/([^/]+)", hr[0]) or [None, ""])[1],
                        "days": [d for _, d in days],
                        "practice": [r[i] if r[i] in ("DNP", "LP", "FP") else "" for i, _ in days],
                        "game_status": gs if gs in ("QUESTIONABLE", "DOUBTFUL", "OUT") else ""})
    return out


def _fetch_pages(teams: list[str], week: str) -> dict[str, list[dict]]:
    """Each club's report for the week, from its own site (or, if that fails, its opponent's copy)."""
    def one(team):
        try:
            r = _http.get(f"https://www.{CLUBS[team][0]}/team/injury-report/week/{week}", timeout=45)
            return team, _parse_page(r.text, week) if r.status_code == 200 else None
        except requests.RequestException:
            return team, None

    with ThreadPoolExecutor(8) as ex:
        got = dict(ex.map(one, teams))
    reports = {}
    for team in teams:
        rows = [r for r in got.get(team) or [] if r["team"] == team]
        if not rows:                                  # the opponent's site shows both clubs
            rows = [r for other in teams if other != team for r in got.get(other) or [] if r["team"] == team]
        reports[team] = rows
    return reports


def _reported_days(rows: list[dict]) -> list[dict]:
    """Keep only the practice days the club has reported so far. A page heads its table with all of the week's
    days from the first report on (Mon/Tue/Wed for a Thursday game, Thu/Fri/Sat for a Monday game, Wed/Thu/Fri
    usually), with the later days blank until they are reported."""
    if not rows:
        return rows
    n = len(rows[0]["days"])
    keep = [i for i in range(n) if any(i < len(r["practice"]) and r["practice"][i] for r in rows)]
    return [{**r, "header_days": r["days"], "days": [r["days"][i] for i in keep],
             "practice": [r["practice"][i] for i in keep]} for r in rows]


# ------------------------------------------------------------------ players
def _id_lookup(ref: dict, season: int):
    """name -> gsis_id: this club's official listings this season, then its roster, then a unique league name."""
    inj = ref["injuries"]
    inj = inj[inj.season.astype(int) == season]
    by_team: dict = {}
    for t, g, n in zip(inj.team.replace(FIX), inj.gsis_id, inj.full_name):
        by_team.setdefault((t, norm(n)), g)
    pl = ref["players"]
    recent = pl[(pl.gsis_id != "") & (pd.to_numeric(pl.last_season, errors="coerce") >= season - 1)]
    for t, g, n in zip(recent.latest_team.replace(FIX), recent.gsis_id, recent.display_name):
        by_team.setdefault((t, norm(n)), g)
    names = recent.assign(k=recent.display_name.map(norm)).drop_duplicates("k", keep=False)
    league = dict(zip(names.k, names.gsis_id))
    return lambda team, name: by_team.get((team, norm(name))) or league.get(norm(name)) or ""


def _official_weeks(ref: dict, after: tuple[int, int], before: tuple[int, int]) -> pd.DataFrame:
    """Official listings of the weeks after the shipped history and before this one, with whether each played."""
    PM = {"Full Participation in Practice": "FP", "Limited Participation in Practice": "LP",
          "Did Not Participate In Practice": "DNP"}
    inj = ref["injuries"].copy()
    inj["season"], inj["week"] = inj.season.astype(int), inj.week.astype(int)
    sw = list(zip(inj.season, inj.week))
    inj = inj[[after < k < before for k in sw]]
    if inj.empty:
        return pd.DataFrame()
    inj["team"] = inj.team.replace(FIX)
    inj = inj.drop_duplicates(KEY + ["gsis_id"])
    out = pd.DataFrame({
        "season": inj.season, "week": inj.week, "game_type": inj.game_type, "team": inj.team, "gsis_id": inj.gsis_id,
        "player": inj.full_name, "position": inj.position,
        "injury": inj.report_primary_injury.where(inj.report_primary_injury != "", inj.practice_primary_injury),
        "game_status_official": inj.report_status.str.upper(),
        "final_practice_official": inj.practice_status.map(PM).fillna("")})
    sc = ref["snap_counts"].copy()
    sc["team"] = sc.team.replace(FIX)
    pfr = dict(zip(ref["players"].gsis_id, ref["players"].pfr_id))
    snaps = sc.assign(n=sc.offense_snaps + sc.defense_snaps + sc.st_snaps)
    by_id = snaps.groupby(KEY + ["pfr_player_id"]).n.sum()
    by_name = snaps.assign(k=snaps.player.map(norm)).groupby(KEY + ["k"]).n.sum()
    have = set(zip(sc.season, sc.week, sc.team))
    played = []
    for r in out.itertuples():
        k = (r.season, r.week, r.team)
        if k not in have:
            played.append(np.nan)
            continue
        n = by_id.get(k + (pfr.get(r.gsis_id, ""),))
        n = by_name.get(k + (norm(r.player),)) if n is None else n
        played.append(float((n or 0) > 0))
    out["played"] = played
    return out


def _snaps(ref: dict, season: int, week: int) -> tuple[dict, set]:
    """This week's snaps by (team, gsis_id), and the clubs whose snap counts are in."""
    sc = ref["snap_counts"]
    sc = sc[(sc.season == season) & (sc.week == week)].copy()
    sc["team"] = sc.team.replace(FIX)
    pfr2gsis = dict(zip(ref["players"].pfr_id, ref["players"].gsis_id))
    sc["gsis_id"] = sc.pfr_player_id.map(pfr2gsis)
    n = sc.offense_snaps + sc.defense_snaps + sc.st_snaps
    return dict(zip(zip(sc.team, sc.gsis_id), n)), set(sc.team)


# ------------------------------------------------------------------ live scores
def _espn(season: int, week: int, game_type: str) -> dict:
    """(away, home) -> state, detail, scores. Empty if ESPN does not answer (the schedule is used instead)."""
    st, wk = (3, {"WC": 1, "DIV": 2, "CON": 3, "SB": 5}[game_type]) if game_type != "REG" else (2, week)
    try:
        r = _http.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
                      params={"seasontype": st, "week": wk, "dates": season}, timeout=30)
        r.raise_for_status()
        events = r.json().get("events", [])
    except (requests.RequestException, ValueError):
        return {}
    out = {}
    for e in events:
        c = e["competitions"][0]
        side = {t["homeAway"]: t for t in c["competitors"]}
        code = lambda t: FROM_ESPN.get(t["team"]["abbreviation"], t["team"]["abbreviation"])
        s = e["status"]["type"]
        out[(code(side["away"]), code(side["home"]))] = {
            "state": {"pre": "scheduled", "in": "live", "post": "final"}.get(s["state"], "scheduled"),
            "detail": s.get("shortDetail", ""),
            "away_score": side["away"].get("score"), "home_score": side["home"].get("score")}
    return out


# ------------------------------------------------------------------ the status log
def _log(season: int, week: int, reports: dict, ids: dict) -> pd.DataFrame:
    """Every game status seen for this week's players, in the order seen (the pages only show the latest)."""
    cols = ["season", "week", "team", "pid", "name", "status", "seen_et"]
    log = pd.read_csv(LOG_FILE, dtype={"pid": str}) if LOG_FILE.exists() else pd.DataFrame(columns=cols)
    log = log[(log.season == season) & (log.week == week)] if len(log) else log
    last = {(r.team, r.pid): r.status for r in log.itertuples()}
    new = []
    stamp = now_et().isoformat(timespec="seconds")
    for team, rows in reports.items():
        for r in rows:
            pid = ids[(team, r["player"])]
            if r["game_status"] and last.get((team, pid)) != r["game_status"]:
                new.append([season, week, team, pid, r["player"], r["game_status"], stamp])
    if new:
        log = pd.concat([log, pd.DataFrame(new, columns=cols)], ignore_index=True)
        _write(LOG_FILE, log.to_csv(index=False))     # only this week is kept
    return log


# ------------------------------------------------------------------ the board
TITLE = {"QUESTIONABLE": "Questionable", "DOUBTFUL": "Doubtful", "OUT": "Out"}


def build_board(refresh: bool = True, today: str | None = None) -> dict:
    """The board for the week of `today` (default: now)."""
    today = today or today_et()
    games_all = _schedule(pd.read_csv(_nflverse("games", 3, refresh=refresh)))
    season, week, game_type = current_week(games_all, today)
    ref = _reference(season, refresh)
    games = games_all[(games_all.season == season) & (games_all.week == week)].sort_values(["kickoff_utc", "game_id"])
    teams = sorted(set(games.home_team) | set(games.away_team))
    week_name = page_week(week, game_type)
    reports = {t: _reported_days(rows) for t, rows in _fetch_pages(teams, week_name).items()}

    # who each listed player is
    lookup = _id_lookup(ref, season)
    ids = {(t, r["player"]): lookup(t, r["player"]) or "name:" + norm(r["player"]) for t, rows in reports.items()
           for r in rows}
    log = _log(season, week, reports, ids)
    seen, seen_names = {}, {}
    for r in log.itertuples():
        seen.setdefault((r.team, r.pid), []).append(TITLE.get(r.status, r.status))
        seen_names[r.pid] = r.name

    # this week's listings in the shape of the training data, after the history
    # (as in training: nflverse's position, and the primary injury only - the pages list every injury)
    pos = dict(zip(ref["players"].gsis_id, ref["players"].position.replace({"SAF": "S"})))
    inj = ref["injuries"].sort_values(["season", "week"], key=lambda c: c.astype(int))
    pos.update(zip(inj.gsis_id, inj.position))       # his latest official listing's position wins
    rows = []
    for team, rs in reports.items():
        for r in rs:
            pr = [p for p in r["practice"]][-3:]
            gid = ids[(team, r["player"])]
            rows.append({"season": season, "week": week, "game_type": game_type, "team": team,
                         "gsis_id": gid, "player": r["player"], "position": pos.get(gid) or r["position"],
                         "injury": re.split(r"[,/]", r["injury"])[0].strip(), "p1": pr[0] if len(pr) > 0 else "", "p2": pr[1] if len(pr) > 1 else "",
                         "p3": pr[2] if len(pr) > 2 else "", "team_days": min(3, len(r["days"])),
                         "game_status_official": r["game_status"],
                         "final_practice_official": next((p for p in reversed(r["practice"]) if p), ""),
                         "played": np.nan})
    now_rows = pd.DataFrame(rows)
    # the Modeller tab: everyone else on the clubs' active rosters too (off the report: no injury listed)
    pl = ref["players"]
    roster = pl[(pl.status == "ACT") & (pd.to_numeric(pl.last_season, errors="coerce") == season)
                & pl.latest_team.replace(FIX).isin(teams) & ~pl.gsis_id.isin(set(now_rows.get("gsis_id", [])))]
    days_in = {t: min(3, max((len(r["days"]) for r in rs), default=0)) for t, rs in reports.items()}
    extra_rows = pd.DataFrame([{"season": season, "week": week, "game_type": game_type, "team": FIX.get(t, t),
                                "gsis_id": g, "player": n, "position": pos.get(g) or ps_, "injury": "Other",
                                "p1": "", "p2": "", "p3": "", "team_days": days_in.get(FIX.get(t, t), 0),
                                "game_status_official": "", "final_practice_official": "", "played": np.nan}
                               for g, n, ps_, t in zip(roster.gsis_id, roster.display_name, roster.position,
                                                       roster.latest_team)])
    hist = pd.read_csv(MODELS / "history_weeks.csv.gz", dtype={"gsis_id": str})
    hist = hist[[k < (season, week) for k in zip(hist.season, hist.week)]]   # only weeks before this one
    last = hist[hist.season == hist.season.max()].week.max()
    extra = _official_weeks(ref, (int(hist.season.max()), int(last)), (season, week))
    # players who could not be identified can't be scored (no history); they still show on the board
    pw = pd.concat([hist, extra, now_rows[now_rows.gsis_id.str.match(r"^\d")] if len(now_rows) else None,
                    extra_rows], ignore_index=True)
    # Where each club is in its week: after its first or second practice report, or with game statuses out. Each
    # stage has its own models (willheplay/model.py STAGES); the first two score everyone on the practice report,
    # the last the players listed Questionable or Doubtful.
    kick = {}
    for g in games.itertuples():
        kick[g.home_team] = kick[g.away_team] = g.kickoff_utc
    stages = {t: _stage(rows, kick.get(t)) for t, rows in reports.items() if rows}
    scored = pd.DataFrame()
    x = table(pw, ref, first=season, labelled_only=False, population="listed")
    x = x[(x.season == season) & (x.week == week)]
    out_rate = float(hist[hist.game_status_official.fillna("").str.upper() == "OUT"].played.mean())
    chances = modeller.build(x, out_rate)
    positions = dict(zip(pd.concat([now_rows.get("gsis_id", pd.Series(dtype=str)), extra_rows.get("gsis_id", pd.Series(dtype=str))]),
                         pd.concat([now_rows.get("position", pd.Series(dtype=str)), extra_rows.get("position", pd.Series(dtype=str))])))
    meta = _modeller_meta(x, reports, ids, stages, games, heads_of(ref), out_rate, positions)
    on_report = {(t, gid) for (t, _), gid in ids.items()}
    x = x[[k in on_report for k in zip(x.team, x.gsis_id)]]
    if len(x):
        x = x.assign(stage=x.team.map(stages))
        x = x[x.stage.notna() & ((x.stage != "final") | x.status.isin(["Questionable", "Doubtful"]))]
        parts = []
        for stage, xs in x.groupby("stage"):
            xs = stage_view(xs, stage)
            for name in available():
                m = load(name, stage)
                xs[f"p_{name}"] = predict(m, xs)
                xs[f"why_{name}"] = explain(m, xs, load_meta(name, stage)["reference"], name, stage)
            parts.append(xs)
        if parts:
            scored = pd.concat(parts).set_index(["team", "gsis_id"])

    snaps, snaps_in = _snaps(ref, season, week)
    heads = heads_of(ref)
    live = _espn(season, week, game_type)
    names = available()
    board = {"season": season, "week": week, "game_type": game_type,
             "label": f"Week {week}" if game_type == "REG" else {"WC": "Wild Card round", "DIV": "Divisional round",
                                                                  "CON": "Conference championships", "SB": "Super Bowl"}[game_type],
             "first_day": games.gameday.min(), "last_day": games.gameday.max(),
             "default_model": DEFAULT if DEFAULT in names else (names[0] if names else None),
             # accuracy shown in the picker: held out 2024-25, once game statuses are out; each stage's is in
             # "stages"
             "models": [{"name": n, "label": ARCHS[n],
                         **load_meta(n, "final").get("accuracy", {}).get("held_out_2024_25", {}),
                         "stages": {s: load_meta(n, s).get("accuracy", {}).get("held_out_2024_25", {}) for s in BOARD_STAGES}}
                        for n in names],
             "latest_report_et": None, "games": []}
    for g in games.itertuples():
        lv = live.get((g.away_team, g.home_team), {})
        state = lv.get("state") or ("final" if not pd.isna(g.result) else "scheduled")
        k = g.kickoff_utc
        game = {"game_id": g.game_id, "tip_utc": k.isoformat() if not pd.isna(k) else None,
                "tip_et": k.tz_convert(ET).strftime("%a %I:%M %p").replace(" 0", " ") if not pd.isna(k) else "",
                "state": state, "status_text": lv.get("detail", ""), "teams": []}
        for side in ("away", "home"):
            code = getattr(g, f"{side}_team")
            score = lv.get(f"{side}_score", getattr(g, f"{side}_score"))
            game["teams"].append({
                "side": side, "code": code, "name": CLUBS[code][1],
                "logo": f"https://a.espncdn.com/i/teamlogos/nfl/500/{ESPN.get(code, code).lower()}.png",
                "score": None if state == "scheduled" or score is None or pd.isna(score) else int(float(score)),
                "players": _team_players(code, reports.get(code, []), stages.get(code), ids, seen, seen_names,
                                         scored, names, snaps if code in snaps_in else None, heads)})
        board["games"].append(game)
    meta["models"] = [{"name": m["name"], "label": m["label"]} for m in board["models"]]
    meta["default_model"] = board["default_model"]
    board["_modeller"] = {"index": meta, "teams": chances}        # update() writes these to their own files
    return board


def heads_of(ref: dict) -> dict:
    """gsis_id -> headshot URL. nfl.com's images are full size (megabytes): ask for a small face crop."""
    return {g: h.replace("/f_auto,q_auto/", "/f_auto,q_auto,w_96,h_96,c_fill,g_face/")
            for g, h in zip(ref["players"].gsis_id, ref["players"].headshot) if isinstance(h, str) and h}


# the practice days before a game on each weekday (clubs not on the page yet)
REPORT_DAYS = {"thu": ["mon", "tue", "wed"], "fri": ["tue", "wed", "thu"], "sat": ["wed", "thu", "fri"],
               "sun": ["wed", "thu", "fri"], "mon": ["thu", "fri", "sat"], "tue": ["fri", "sat", "mon"],
               "wed": ["sat", "mon", "tue"]}


def _modeller_meta(x, reports, ids, stages, games, heads, out_rate, positions) -> dict:
    """Who the Modeller tab can look up, with his actual practice days and game status this week."""
    actual = {}
    for t, rows in reports.items():
        for r in rows:
            days = "".join({"DNP": "D", "LP": "L", "FP": "F"}.get(v, "N") for v in r["practice"][:3])
            g = {"QUESTIONABLE": "Q", "DOUBTFUL": "D", "OUT": "O"}.get(r["game_status"], "")
            actual[(t, ids[(t, r["player"])])] = (days, g)
    teams = {}
    for g in games.itertuples():
        k = g.kickoff_utc
        for side, code, opp in (("away", g.away_team, g.home_team), ("home", g.home_team, g.away_team)):
            rows = reports.get(code) or []
            header = (rows[0].get("header_days") if rows else None) or \
                REPORT_DAYS.get(k.tz_convert(ET).strftime("%a").lower() if not pd.isna(k) else "sun")
            teams[code] = {"name": CLUBS[code][1], "opponent": opp, "home": side == "home",
                           "logo": f"https://a.espncdn.com/i/teamlogos/nfl/500/{ESPN.get(code, code).lower()}.png",
                           "kickoff_et": k.tz_convert(ET).strftime("%a %I:%M %p").replace(" 0", " ") if not pd.isna(k) else "",
                           "days": [d.title() for d in header[-3:]], "reported": max((len(r["days"]) for r in rows), default=0),
                           "final": stages.get(code) == "final"}
    players = []
    for r in x.sort_values("player").itertuples():
        n = teams.get(r.team, {}).get("reported", 0)
        days, g = actual.get((r.team, r.gsis_id), ("N" * n, ""))
        days = (days + "N" * n)[:n].ljust(3, "-")
        g = g or ("C" if teams.get(r.team, {}).get("final") else "-")
        players.append({"id": r.gsis_id, "name": r.player, "team": r.team, "position": positions.get(r.gsis_id) or "",
                        "pos_group": r.pos_group, "headshot": heads.get(r.gsis_id), "days": days, "status": g,
                        "on_report": (r.team, r.gsis_id) in actual})
    return {"keys": modeller.KEYS, "out_rate": round(out_rate, 3), "teams": teams, "players": players}


# the page's position labels -> the model's groups (QB RB WR TE OL DL LB DB ST)
PAGE_POS = {**POS, "OG": "OL", "EDGE": "DL", "ED": "DL", "SAF": "DB", "NB": "DB", "HB": "RB", "KR": "ST",
            "PR": "ST"}


def pos_group(position: str) -> str:
    """'C/G' -> OL: the first position listed."""
    return PAGE_POS.get(str(position).split("/")[0].strip().upper(), "other")


def _stage(rows: list[dict], kickoff) -> str:
    """'final' once the club's game statuses are out, else 'day1' or 'day2' by the practice reports so far.
    Statuses are out when any is given, when the third practice report is in, or once the evening of the last day
    in the page's table has passed (a club can clear everyone on its final report, leaving that day blank) or the
    game has started."""
    days = max(len(r["days"]) for r in rows)
    if any(r["game_status"] for r in rows) or days >= 3:
        return "final"
    now = now_et()
    if not pd.isna(kickoff):
        k = kickoff.tz_convert(ET)
        if now >= k:
            return "final"
        header = rows[0].get("header_days") or rows[0]["days"]
        if header:                                    # the last report day: the latest such weekday before the game
            back = (k.weekday() - DAYS.index(header[-1])) % 7 or 7
            last = (k - pd.Timedelta(days=back)).normalize().replace(hour=18)
            if now >= last:
                return "final"
    return "day1" if days <= 1 else "day2"


def _team_players(team, rows, stage, ids, seen, seen_names, scored, names, snaps, heads) -> list[dict]:
    """The club's players on the board (see the module docstring), ruled out first, status removed last."""
    out, on_page = [], set()
    for r in rows:
        pid = ids[(team, r["player"])]
        on_page.add(pid)
        trail = [p for p in r["practice"] if p]
        hist = seen.get((team, pid), [])
        status = TITLE.get(r["game_status"], "")
        p = {"person_id": pid, "name": r["player"], "position": r["position"], "pos_group": pos_group(r["position"]),
             "headshot": heads.get(pid) or None,
             "reason": r["injury"] or None, "practice": dict(zip(r["days"], r["practice"])), "stage": stage,
             "upgraded": False, "downgraded": False, "pending": False, "p_play": None, "why": None, "models": None}
        if stage != "final":                          # game status not out yet: chance from his practice so far
            p.update(status=trail[-1] if trail else "Listed", path=trail or ["Listed"], pending=True)
        elif status in ("Questionable", "Doubtful"):
            p.update(status=status, path=trail + _dedupe(hist or [status]))
        elif status == "Out":
            p.update(status="Out", path=trail + _dedupe(hist or ["Out"]), downgraded=True)
        else:                                         # on the practice report, no game status: expected to play
            p.update(status="Cleared", path=trail + _dedupe(hist) + ["Cleared"], upgraded=True)
        if not p["upgraded"] and not p["downgraded"] and (team, pid) in scored.index:
            x = scored.loc[(team, pid)]
            x = x.iloc[0] if isinstance(x, pd.DataFrame) else x
            p["models"] = {n: {"p_play": round(float(x[f"p_{n}"]), 4),
                               "why": x[f"why_{n}"] if isinstance(x[f"why_{n}"], str) else None} for n in names}
        out.append(p)
    for (t, pid), hist in seen.items():                # listed earlier, since taken off the page altogether
        if t == team and pid not in on_page and any(s in ("Questionable", "Doubtful") for s in hist):
            out.append({"person_id": pid, "name": seen_names.get(pid, pid), "position": "", "pos_group": "other", "headshot": heads.get(pid) or None,
                        "reason": None, "practice": {}, "status": "Cleared", "path": _dedupe(hist) + ["Cleared"],
                        "upgraded": True, "downgraded": False, "pending": False, "p_play": None, "why": None,
                        "models": None})
    for p in out:
        m = (p["models"] or {}).get(DEFAULT) or next(iter((p["models"] or {}).values()), None)
        if m:
            p["p_play"], p["why"] = m["p_play"], m["why"]
        n = snaps.get((team, p["person_id"])) if snaps is not None else None
        p["snaps"] = None if snaps is None else int(n or 0)
        p["result"] = None if snaps is None else ("played" if n and n > 0 else "dnp")
    order = {"Out": -1, "Cleared": 3}                # ruled out first, then by chance, status removed last
    out.sort(key=lambda p: (order.get(p["status"], 2), -(p["p_play"] if p["p_play"] is not None else -1), p["name"]))
    return out


def _dedupe(seq: list) -> list:
    return [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]


def read_board() -> dict:
    """The last board written (empty until the first update finishes)."""
    return json.loads(BOARD_FILE.read_text(encoding="utf-8")) if BOARD_FILE.exists() else {"games": []}


def update(refresh: bool = True, today: str | None = None) -> dict:
    """Fetch, score and write data/live/board.json. Thread-safe; returns the status dict."""
    if not _lock.acquire(blocking=False):
        return read_status()
    t0 = time.time()
    try:
        _write_status(running=True, started=now_et().isoformat(timespec="seconds"))
        board = build_board(refresh, today)
        # when the practice reports last changed (the page's "Practice report 4:05 PM")
        digest = hashlib.md5(json.dumps([[p["person_id"], p["practice"], p["status"]] for g in board["games"]
                                         for t in g["teams"] for p in t["players"]]).encode()).hexdigest()
        s = read_status()
        same_week = s.get("week_key") == f"{board['season']}-{board['week']}"
        changed = not same_week or s.get("reports_digest") != digest
        board["latest_report_et"] = (now_et().isoformat(timespec="seconds") if changed else s.get("latest_report")) \
            if any(t["players"] for g in board["games"] for t in g["teams"]) else None
        board["updated_et"] = now_et().isoformat(timespec="seconds")
        mod = board.pop("_modeller")
        mod["index"]["updated_et"] = board["updated_et"]
        MODELLER.mkdir(parents=True, exist_ok=True)
        for t, players in mod["teams"].items():
            _write(MODELLER / f"{t}.json", json.dumps(players, separators=(",", ":")))
        _write(MODELLER / "index.json", json.dumps(mod["index"], default=str, separators=(",", ":")))
        _write(BOARD_FILE, json.dumps(board, default=str))
        _write_status(running=False, ok=True, seconds=round(time.time() - t0), error="", reports_digest=digest,
                      week_key=f"{board['season']}-{board['week']}", latest_report=board["latest_report_et"],
                      players=sum(len(t["players"]) for g in board["games"] for t in g["teams"]),
                      finished=board["updated_et"])
    except Exception as e:  # keep the server alive; surface the error
        _write_status(running=False, ok=False, seconds=round(time.time() - t0), error=repr(e)[-2000:],
                      finished=now_et().isoformat(timespec="seconds"))
    finally:
        _lock.release()
    return read_status()


if __name__ == "__main__":
    import sys
    print(update(today=sys.argv[1] if len(sys.argv) > 1 else None))
