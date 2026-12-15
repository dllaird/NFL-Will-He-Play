"""Read practice-report tables and text lists out of a web page (team news article or archived team page).

parse_page() returns one row per team x player x day. The club each table belongs to is settled by the
official end-of-week list for that game (nflverse), then by the heading above the table, then by position.
"""
import csv
import datetime as dt
import re
from collections import defaultdict

from nflscrape import NICK, REF, extract

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DAY_RE = re.compile(r"^\W*(mon|tue|wed|thu|fri|sat|sun)[a-z]*\b", re.I)

# schedule: team -> sorted [(gameday, season, week, game_type, opponent)]
sched = defaultdict(list)
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
for g in csv.DictReader(open(REF / "nflverse_games.csv", encoding="utf-8")):
    d = dt.date.fromisoformat(g["gameday"])
    h, a = FIX.get(g["home_team"], g["home_team"]), FIX.get(g["away_team"], g["away_team"])
    sched[h].append((d, int(g["season"]), int(g["week"]), g["game_type"], a))
    sched[a].append((d, int(g["season"]), int(g["week"]), g["game_type"], h))
for v in sched.values():
    v.sort()


def next_game(team, date):
    for g in sched[team]:
        if 0 <= (g[0] - date).days <= 7:
            return g
    return None


def practice(s):
    u = s.strip().lower()
    if re.search(r"\bdnp\b|did not|\bout\b|^dn$|^np$|no practice|not practic", u):
        return "DNP"
    if re.search(r"\blp\b|limited|^lim", u):
        return "LP"
    if re.search(r"\bfp\b|full", u):
        return "FP"
    return ""


def game_status(s):
    m = re.search(r"out|doubtful|questionable|probable", s.lower())
    return m.group(0).upper() if m else ""


DAY_IN = re.compile(r"\b(mon|tue|wed|thu|fri|sat|sun)(?:day|sday|nesday|s|rs|rsday|urday)?\.?\s*\*?$", re.I)
DATE_RE = re.compile(r"^\W*(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\W*$")


def day_of(cell, ref):
    """Weekday key for a header cell: a day name ("Wed.", "THURS") or a date ("10/19/2016", "10/19")."""
    m = DAY_RE.match(cell) or DAY_IN.search(cell)
    if m and len(cell) < 30:
        return m.group(1).lower()
    m = DATE_RE.match(cell)
    if m:
        mo, da, yr = int(m.group(1)), int(m.group(2)), m.group(3)
        yr = (int(yr) + 2000 if len(yr) == 2 else int(yr)) if yr else ref.year + (mo == 1 and ref.month == 12) - (mo == 12 and ref.month == 1)
        try:
            return DAYS[dt.date(yr, mo, da).weekday()]
        except ValueError:
            return None
    return None


def header(rows, ref):
    """Find the header row: the first of the top rows holding at least two day names (or dates)."""
    for i, r in enumerate(rows[:4]):
        days = [(j, day_of(c, ref)) for j, c in enumerate(r) if day_of(c, ref)]
        low = [c.lower() for c in r]
        col = lambda pat: next((j for j, c in enumerate(low) if re.search(pat, c) and not day_of(r[j], ref)), None)
        if len(days) >= 2 or (len(days) == 1 and col(r"injur") is not None and col(r"player|name") is not None):
            return i, days, col(r"player|name"), col(r"^pos"), col(r"injur"), col(r"status|designation")
    return None


def team_in(text, allowed):
    """The allowed team whose nickname appears last in the text."""
    best, pos = None, -1
    low = text.lower()
    for nick, ab in NICK.items():
        if ab in allowed:
            p = low.rfind(nick)
            if p > pos:
                best, pos = ab, p
    return best


def norm(s):
    s = re.sub(r"[.'’`*]", "", str(s).lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"[^a-z]", "", s)


# official end-of-week lists (nflverse): (season, week, team) -> set of name keys, used to tell which club a
# table belongs to when the article lists the opponent first or has no heading
official = defaultdict(set)
for f in sorted(REF.glob("nflverse_injuries_*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        k = (int(r["season"]), int(r["week"]), FIX.get(r["team"], r["team"]))
        official[k].add(norm(r["full_name"]))
        official[k].add(norm(r["first_name"][:1] + r["last_name"]))


def roster_hits(names, key):
    known = official.get(key, ())
    return sum(any(k and (k == n or (len(k) > 5 and k in n)) for k in known) for n in names)


TOK = r"DNP|LP|FP|Limited|Full|Did [Nn]ot [Pp]articipate|Did [Nn]ot [Pp]ractice"
LINE = re.compile(r"^(?:No\.\s*\d+\s+)?(?:([A-Z]{1,4}(?:/[A-Z]{1,4})?)\s+)?"
                  r"([A-Z][\w.'’-]*(?: (?:[A-Z][\w.'’-]*|de|van|von|St\.)){1,3})\s*(?:,|\(| - | – | — )")
INLINE = re.compile(r"\b(DNP|LP|FP)\s*\((Mon|Tue|Wed|Thu|Fri|Sat|Sun)", re.I)
GS = {"OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE"}
PRAC_HEAD = re.compile(r"^\W*(did not participate|did not practice|dnp|limited|full)(?: participation| availability)?"
                       r"(?: in practice)?\W*$", re.I)


BAD_NAME = re.compile(r"(?i)^(limited|full|did not|no players|removed|practice|participation|game status|"
                      r"not listed|out\b|questionable|doubtful|probable)")


def player_line(line, team, day, gs):
    """One 'POS Name (injury) - STATUS' line -> items (team, name, pos, injury, day, raw status, game status)."""
    m = LINE.match(line)
    if not m or BAD_NAME.match(m.group(2)) or not re.search(r"\b(?:" + TOK + r")\b", line):
        return
    pos, name = m.group(1) or "", m.group(2)
    rest = line[m.end() - 1:]
    inj = re.search(r"\(([^)]*)\)", rest)
    if inj and not re.fullmatch(TOK, inj.group(1)):
        inj = re.sub(r"^(?:" + TOK + r")\s*-\s*", "", inj.group(1))    # "(DNP - Quad)"
    elif inj:                                   # "(DNP) Toe"
        inj = rest[rest.find(")") + 1:]
    else:
        inj = rest.strip(" ,(-–").split("(")[0].split(" - ")[0]
    g2 = re.search(r"Game Status:\s*([A-Za-z]+)", line)
    gstat = game_status(g2.group(1)) if g2 else gs
    multi = INLINE.findall(rest)
    if multi:
        for raw, d in multi:
            yield team, name, pos, inj.strip(), d.lower(), raw, gstat
    elif day:
        toks = re.findall(r"\b(" + TOK + r")\b", rest)
        if toks:
            yield team, name, pos, inj.strip(), day, toks[-1], gstat


def text_list(text, site, pair, default_day=None):
    """Statuses written as lines of text: 'RB James Conner (Shoulder) - DNP' under a day heading, or
    'G Ben Bredeson (shoulder) - LP (Thurs.), LP (Friday), DNP (Sat.)'. Yields one item per player-day.
    default_day is used when the page has no day headings (a single-day report named in its title)."""
    team, day, gs, head = site, default_day, "", ""
    for line in text.split("\n"):
        if re.match(r"\W*removed from", line, re.I) and ":" in line:   # "REMOVED FROM LIST: CB A (FP), S B (FP)"
            for piece in re.split(r"(?<=\)),\s*", line.split(":", 1)[1]):
                yield from player_line(piece.strip(), team, day, "")
            continue
        if len(line) > 260:
            continue
        ph = PRAC_HEAD.match(line)
        if ph:                                    # "LIMITED PARTICIPATION" heading: applies to the lines below
            head = {"d": "DNP", "l": "LP", "f": "FP"}[ph.group(1)[0].lower()]
            continue
        has_tok = re.search(r"\b(?:" + TOK + r")\b", line)
        if not has_tok and len(line) < 70:
            m = DAY_RE.match(line)
            if m and len(line) < 45:
                day, gs, head = m.group(1).lower(), "", ""
                continue
            if line.strip().rstrip(":").upper() in GS:
                gs, head = line.strip().rstrip(":").upper(), ""
                continue
            if re.match(r"game status", line, re.I):
                day = None
                continue
            t = team_in(line, pair) if not line.rstrip().endswith(".") else None
            if t:
                team, gs, head = t, "", ""
                continue
            m = LINE.match(line)
            if m and head and day and not BAD_NAME.match(m.group(2)):   # player under a participation heading
                yield team, m.group(2), m.group(1) or "", line[m.end():].strip(" -–"), day, head, gs
            continue
        yield from player_line(line, team, day, gs)


POSITIONS = set("QB RB HB FB WR TE OL OT T G C OG LT RT LG RG DL DE DT NT LB OLB ILB MLB EDGE CB S SS FS DB K P "
                "LS KR PR SAF DB/S G/T C/G T/G G/C OT/G".split())
COLS = ["season", "week", "game_type", "team", "player", "position", "injury", "day", "status", "status_raw",
        "game_status", "source_team", "source_date", "team_from", "url"]


def split_player(cell, pos=""):
    """'Aaron Banks, G' / 'HB Chase Brown' / 'Adams, Davante' / 'Jason Cabinda**' -> (name, position)."""
    s = re.sub(r"[*†‡^#]+", "", cell).strip()
    s = re.sub(r"^No\.\s*\d+\s+", "", s)
    if "," in s:
        a, b = [x.strip() for x in s.split(",", 1)]
        if b.upper() in POSITIONS or re.fullmatch(r"[A-Z]{1,4}(/[A-Z]{1,4})?", b):
            return a, pos or b
        if re.fullmatch(r"(?i)(jr|sr|ii|iii|iv)\.?", b):
            return f"{a} {b}", pos
        if len(b.split()) <= 2:
            return f"{b} {a}", pos           # Last, First
    m = re.match(r"^([A-Z]{1,4}(?:/[A-Z]{1,4})?)\s+(\S.*)$", s)
    if m and m.group(1) in POSITIONS:
        return m.group(2), pos or m.group(1)
    m = re.match(r"^(.*\S)\s+\(([A-Z]{1,4})\)$", s)
    if m and m.group(2) in POSITIONS:
        return m.group(1), pos or m.group(2)
    return s, pos


def find_tables(e, ref):
    """Every table on the page that has day columns, with its header layout."""
    out = []
    for t in e.tables:
        h = header(t["rows"], ref)
        if h:
            hi, days, pc, posc, injc, stc = h
            pc = 0 if pc is None else pc
            # names as the official lists write them ("Canady, Maurice" and "Aaron Banks, G" both occur)
            names = [norm(split_player(r[pc])[0]) for r in t["rows"][hi + 1:] if len(r) > pc and r[pc].strip()]
            out.append({"t": t, "hi": hi, "days": days, "pc": pc, "posc": posc, "injc": injc, "stc": stc,
                        "names": names})
    return out


def game_score(tables, site, g):
    """How well a page's tables fit a game: players found on the two clubs' official lists for that week."""
    return sum(max(roster_hits(tb["names"], (g[1], g[2], x)) for x in (site, g[4])) for tb in tables)


def parse_page(page, site, date, game=None, url="", body_only=True, candidates=None, min_score=0,
               default_day=None):
    """Rows of COLS for one page.

    site: the club whose site the page is from. date: publication or capture date. game: the game the page is
    about, as (gameday, season, week, game_type, opponent); or pass `candidates` (several games) and the one
    that fits the players best is used (pages scoring under min_score are dropped).
    """
    info = {"tables": 0, "day_tables": 0, "players": 0, "kind": "", "season": "", "week": "", "game_type": ""}
    if not page:
        info["kind"] = "missing"
        return [], info
    i = page.find("<article") if body_only else -1
    e = extract(page[i:] if i >= 0 else page)
    info["tables"] = len(e.tables)
    tables = find_tables(e, date)
    if candidates is not None:
        scored = sorted(((game_score(tables, site, g), g) for g in candidates), key=lambda x: -x[0])
        if not scored or scored[0][0] < min_score:
            info["kind"] = "no matching game"
            return [], info
        game = scored[0][1]
    g = game
    if g:
        info.update(season=g[1], week=g[2], game_type=g[3])
    pair = [site, g[4]] if g else [site]
    rows, used = [], []
    base = [info["season"], info["week"], info["game_type"]]
    for tb in tables:
        t, hi, days, pc = tb["t"], tb["hi"], tb["days"], tb["pc"]
        info["day_tables"] += 1
        title_row = " ".join(" ".join(r) for r in t["rows"][:hi])
        label = t["pre_new"].split("Copied!")[-1][-80:]      # the heading right above the table
        hits = {x: roster_hits(tb["names"], (g[1], g[2], x)) for x in pair} if g else {}
        ranked = sorted(hits, key=hits.get, reverse=True)
        team, how = None, ""
        if ranked and hits[ranked[0]] >= 2 and hits[ranked[0]] >= 2 * (hits[ranked[-1]] if len(ranked) > 1 else 0) + 1:
            team, how = ranked[0], "roster"                  # the official list for that week settles it
        if not team:
            team, how = team_in(title_row, pair) or team_in(label, pair), "label"
        if not team or (team in used and how != "roster"):
            rest = [x for x in pair if x not in used]
            team, how = (rest[0] if rest else None), "order"
        if not team:
            continue
        used.append(team)
        for r in t["rows"][hi + 1:]:
            if len(r) <= max(j for j, _ in days) or not r[pc].strip():
                continue
            if day_of(r[days[0][0]], date) or r[pc].lower() in ("player", "name"):
                continue                                      # repeated header
            cell = lambda c: r[c] if c is not None and c < len(r) else ""
            name, pos = split_player(r[pc], cell(tb["posc"]))
            info["players"] += 1
            for j, day in days:
                rows.append(base + [team, name, pos, cell(tb["injc"]), day, practice(r[j]), r[j],
                                    game_status(cell(tb["stc"])), site, str(date), how, url])
    n_text = 0
    if not info["day_tables"]:
        for team, name, pos, inj, day, raw, gs in text_list(e.text, site, pair, default_day):
            rows.append(base + [team, name, pos, inj, day, practice(raw), raw, gs, site, str(date), "text", url])
            n_text += 1
        info["players"] = n_text
    if info["day_tables"]:
        info["kind"] = "day table"
    elif n_text >= 3:
        info["kind"] = "text list"
    elif len(re.findall(r"\b(DNP|LP|FP)\b|\((?:Limited|Full|Did not participate|Did not practice)", e.text)) >= 6:
        info["kind"] = "status words in prose"
    elif e.tables and any(re.search(r"status|participation|injur", " ".join(t["rows"][0]).lower())
                          for t in e.tables if t["rows"]):
        info["kind"] = "other table"
    else:
        info["kind"] = "prose"
    return rows, info
