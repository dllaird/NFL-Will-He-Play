"""The model's inputs: one row per Questionable or Doubtful listing, everything known before kickoff.

table(pw, ref) is shared by scripts/model_table.py (the training table) and the live board (willheplay/live.py),
so both build the inputs the same way.

pw   player-weeks: one row per player on a club's report for a game, with columns season, week, game_type, team,
     gsis_id, player, position, injury, p1, p2, p3 (daily practice, earliest first: DNP / LP / FP / blank),
     team_days (practice days found for the club that week), game_status_official (QUESTIONABLE, DOUBTFUL, OUT,
     ...), final_practice_official (DNP / LP / FP) and played (1 / 0, blank when not known yet).
ref  nflverse tables: games, players, snap_counts (all seasons), injuries (all seasons).

The rows returned are the Questionable / Doubtful listings from season `first` on; with labelled_only=False the
listings without a played value (games not played yet) are kept too.

Inputs:
  report    status, final practice status, the daily practice statuses (only for team-weeks where all three
            practice days were found), the injury, how many injuries are listed
  player    position, experience, draft round, age, snap share over his team's last four games, whether he
            played last game, last week's report status, weeks in a row on the report, his record when listed
            Questionable (from 2015 on)
  game      home, postseason, weekday, rest days, after a bye, team game number, point spread, total, division, dome
  team      how often the club's Questionable players have played (this season so far and last season)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
KEY = ["season", "week", "team"]

INJ = [("concussion", r"concuss|head"), ("neck", r"neck|stinger|cervical"),
       ("illness", r"illness|sick|flu|covid|virus|migraine"),
       ("not_injury", r"not injury|nir|rest|personal|resting|non-injury|suspension|family"),
       ("hamstring", r"hamstring"), ("soft_tissue", r"calf|groin|quad|thigh|adductor|hip flexor|abductor"),
       ("knee", r"knee|acl|mcl|meniscus|patella"), ("ankle", r"ankle"),
       ("foot", r"foot|toe|heel|achilles|plantar|lisfranc|turf"),
       ("upper_limb", r"shoulder|elbow|hand|wrist|finger|thumb|forearm|arm|bicep|tricep|clavicle"),
       ("torso", r"back|rib|chest|abdom|oblique|pectoral|hip|core|sternum|pelvis|glute|side|lumbar"),
       ("other", r".")]
POS = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", "T": "OL", "G": "OL", "C": "OL", "OL": "OL",
       "OT": "OL", "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
       "CB": "DB", "S": "DB", "SS": "DB", "FS": "DB", "DB": "DB", "K": "ST", "P": "ST", "LS": "ST"}


LIST_RATE = 0.66     # share of practice-report listings who play (2016-2023), the records' prior
DNP_RATE = 0.20      # share who play after a week ending in no practice


def norm(s) -> str:
    """Name key: lower case letters only, no suffixes ('A.J. Brown Jr.' -> 'ajbrown')."""
    s = re.sub(r"[.'’`*]", "", str(s).lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"[^a-z]", "", s)


def injury_group(s) -> str:
    s = str(s).lower()
    if not s or s == "nan":
        return "unknown"
    first = re.split(r"[,/;]| and ", s)[0]
    return next(name for name, pat in INJ if re.search(pat, first))


def sides_of(games: pd.DataFrame) -> pd.DataFrame:
    """One row per club per game: rest, spread from the club's side, team game number."""
    games = games[games.season >= 2015].copy()
    for c in ("home_team", "away_team"):
        games[c] = games[c].replace(FIX)
    sides = pd.concat([
        games.assign(team=games.home_team, opponent=games.away_team, home=1, rest=games.home_rest,
                     spread=games.spread_line),                  # spread_line > 0: home team favoured
        games.assign(team=games.away_team, opponent=games.home_team, home=0, rest=games.away_rest,
                     spread=-games.spread_line)])
    sides["gamedate"] = pd.to_datetime(sides.gameday)
    sides = sides.sort_values(["team", "gamedate"])
    sides["team_game_no"] = sides.groupby(["team", "season"]).cumcount() + 1
    return sides[KEY + ["game_id", "gamedate", "weekday", "rest", "spread", "total_line", "div_game", "roof",
                        "team_game_no", "home"]]


def table(pw: pd.DataFrame, ref: dict, first: int = 2016, labelled_only: bool = True,
          population: str = "qd") -> pd.DataFrame:
    games, pl, sc, inj = ref["games"], ref["players"].copy(), ref["snap_counts"].copy(), ref["injuries"].copy()
    pw = pw.copy()
    for c in ("p1", "p2", "p3"):
        if c not in pw:
            pw[c] = np.nan
    if "team_days" not in pw:
        pw["team_days"] = 0
    sides = sides_of(games)

    # ---- snaps: every player's share of his team's snaps, by game ----------------------------------------------
    pfr2gsis = dict(zip(pl.pfr_id, pl.gsis_id))
    sc["team"] = sc.team.replace(FIX)
    sc["gsis_id"] = sc.pfr_player_id.map(pfr2gsis)
    sc = sc[sc.gsis_id.notna() & (sc.gsis_id != "")]
    sc["share"] = sc[["offense_pct", "defense_pct"]].max(axis=1)
    sc["snaps"] = sc.offense_snaps + sc.defense_snaps + sc.st_snaps
    sc = sc.groupby(KEY + ["gsis_id"], as_index=False).agg(share=("share", "max"), st=("st_pct", "max"),
                                                             snaps=("snaps", "sum"))
    # player x team-game grid over the team's games, so a game he missed counts as 0
    roster = pd.concat([pw[KEY + ["gsis_id"]], sc[KEY + ["gsis_id"]]]).dropna().drop_duplicates()
    grid = roster.merge(sides[KEY + ["team_game_no", "gamedate"]], on=KEY)
    grid = grid.merge(sc, on=KEY + ["gsis_id"], how="left")
    have_snaps = set(map(tuple, sc[KEY].drop_duplicates().values))
    grid["has_counts"] = [k in have_snaps for k in zip(grid.season, grid.week, grid.team)]
    grid["played_g"] = np.where(grid.has_counts, (grid.snaps.fillna(0) > 0).astype(float), np.nan)
    grid["share"] = np.where(grid.has_counts, grid.share.fillna(0), np.nan)

    # his last four games for this team this season (before this one)
    g = grid.sort_values(["gsis_id", "team", "season", "team_game_no"])
    grp = g.groupby(["gsis_id", "team", "season"])
    g["share_last4"] = grp.share.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    g["played_last4"] = grp.played_g.transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    g["played_last"] = grp.played_g.shift(1)
    g["share_last"] = grp.share.shift(1)
    hist = g[KEY + ["gsis_id", "share_last4", "played_last4", "played_last", "share_last"]]
    # last season's average share when he played (helps in week 1)
    ps = grid[grid.played_g == 1].groupby(["gsis_id", "season"]).share.mean().rename("share_prev_season").reset_index()
    ps["season"] += 1

    # ---- report history: last week's status and weeks in a row on the report ------------------------------------
    inj["season"] = inj.season.astype(int)
    inj["week"] = inj.week.astype(int)
    inj["team"] = inj.team.replace(FIX)
    # every listing in pw is on the report that week, whether or not nflverse has the week yet
    cur = pw[KEY + ["gsis_id"]].dropna().assign(
        report_status=pw.game_status_official.fillna("").str.title().where(
            pw.game_status_official.fillna("").isin(["QUESTIONABLE", "DOUBTFUL", "OUT"]), ""))
    have = set(zip(inj.season, inj.week, inj.team, inj.gsis_id))
    cur = cur[[k not in have for k in zip(cur.season, cur.week, cur.team, cur.gsis_id)]]
    inj = pd.concat([inj[KEY + ["gsis_id", "report_status"]], cur], ignore_index=True)
    inj = inj.drop_duplicates(KEY + ["gsis_id"])
    inj = inj.merge(sides[KEY + ["team_game_no"]], on=KEY)
    inj["rs"] = inj.report_status.str.upper().replace({"": "PRACTICE_ONLY"})
    inj = inj.sort_values(["gsis_id", "team", "season", "team_game_no"])
    gi = inj.groupby(["gsis_id", "team", "season"])
    inj["prev_no"] = gi.team_game_no.shift(1)
    inj["prev_rs"] = np.where(inj.prev_no == inj.team_game_no - 1, gi.rs.shift(1), "NONE")
    run = (inj.prev_no != inj.team_game_no - 1).groupby([inj.gsis_id, inj.team, inj.season]).cumsum()
    inj["streak"] = inj.groupby([inj.gsis_id, inj.team, inj.season, run]).cumcount()     # earlier weeks in a row
    rep = inj[KEY + ["gsis_id", "prev_rs", "streak"]]

    # ---- every listing, in date order, with the records built from the listings before it ----------------------
    d = pw[pw.gsis_id.notna() & (pw.gsis_id != "")].copy()
    d = d.merge(sides.drop(columns=[c for c in ("home",) if c in d]), on=KEY, how="left").merge(hist, on=KEY + ["gsis_id"], how="left")
    d = d.merge(ps, on=["gsis_id", "season"], how="left").merge(rep, on=KEY + ["gsis_id"], how="left")
    d["played"] = pd.to_numeric(d.played, errors="coerce")
    gs = d.game_status_official.fillna("").str.upper()
    d["status"] = gs.map({"QUESTIONABLE": "Questionable", "DOUBTFUL": "Doubtful", "OUT": "Out"}).fillna("No status")
    d = d.sort_values(["gamedate", "gsis_id"]).reset_index(drop=True)
    lab = d.played.notna().astype(int)                  # only games with a result count in a record
    y = d.played.fillna(0)
    by = d.gsis_id

    def before(x):                                    # total over his earlier listings (2015 on)
        return x.groupby(by).cumsum() - x

    # career record when Questionable
    isq = ((d.status == "Questionable") & (lab == 1)).astype(int)
    d["q_before"], d["q_played_before"] = before(isq), before(isq * y)
    # career record on the practice report at all, after a week ending in no practice, and rest days
    dnp = ((d.final_practice_official == "DNP") & (lab == 1)).astype(int)
    rest = (d.injury.map(injury_group) == "not_injury").astype(int)
    d["list_before"], d["list_played_before"] = before(lab), before(lab * y)
    d["dnp_before"], d["dnp_played_before"] = before(dnp), before(dnp * y)
    d["rest_before"] = before(rest)

    # the club's play rates, this season before this week and all of last season: its Questionable players, and
    # everyone on its practice report
    def club_rate(rows, name):
        tw = rows.groupby(["team", "season", "team_game_no"]).played.agg(["sum", "count"]).reset_index()
        tw = tw.sort_values(["team", "season", "team_game_no"])
        tw[f"{name}_played"] = tw.groupby(["team", "season"])["sum"].cumsum() - tw["sum"]
        tw[f"{name}_listed"] = tw.groupby(["team", "season"])["count"].cumsum() - tw["count"]
        ts = rows[rows.played.notna()].groupby(["team", "season"]).played.agg(**{f"{name}_prev_played": "sum",
                                                                                f"{name}_prev_listed": "count"})
        ts = ts.reset_index()
        ts["season"] += 1
        return tw[["team", "season", "team_game_no", f"{name}_played", f"{name}_listed"]], ts

    q = d[d.status == "Questionable"]
    for rows, name in ((q[q.played.notna()] if labelled_only else q, "t"), (d, "l")):
        tw, ts = club_rate(rows, name)
        d = d.merge(tw, on=["team", "season", "team_game_no"], how="left").merge(ts, on=["team", "season"], how="left")
        for c in (f"{name}_played", f"{name}_listed", f"{name}_prev_played", f"{name}_prev_listed"):
            d[c] = d[c].fillna(0)

    # the population: Questionable / Doubtful listings, or everyone on the practice report
    if population == "qd":
        d = d[d.status.isin(["Questionable", "Doubtful"])]
    if labelled_only:
        d = d[d.played.notna()]
    d = d.reset_index(drop=True)

    # player background
    pl["rookie_season"] = pd.to_numeric(pl.rookie_season, errors="coerce")
    pl["draft_round"] = pd.to_numeric(pl.draft_round, errors="coerce")
    pl["birth"] = pd.to_datetime(pl.birth_date, errors="coerce")
    d = d.merge(pl[["gsis_id", "rookie_season", "draft_round", "birth"]].drop_duplicates("gsis_id"), on="gsis_id",
                how="left")

    # ---- inputs -------------------------------------------------------------------------------------------------
    out = pd.DataFrame({
        "season": d.season, "week": d.week, "team": d.team, "game_id": d.game_id, "gsis_id": d.gsis_id,
        "player": d.player, "played": d.played, "status": d.status,
        "final_practice": d.final_practice_official.fillna("none").replace("", "none"),
    })
    full = d.team_days >= 3
    # The official final practice status is the last day's: use it where the scraped last day lacks the player
    # (6% of full weeks; where both exist they agree 99%).
    fin = d.final_practice_official.where(d.final_practice_official.isin(["DNP", "LP", "FP"]))
    d["p3"] = d.p3.where(d.p3.isin(["DNP", "LP", "FP"]), fin)
    for i, c in enumerate(("p1", "p2", "p3"), 1):
        # with all three days found, a day he is missing from is a day he was not on the report
        out[f"day{i}"] = np.where(full, d[c].fillna("NL").replace("", "NL"), "unknown")
    out["full_week"] = full.astype(int)
    known = out[["day1", "day2", "day3"]]
    for s in ("DNP", "LP", "FP", "NL"):
        out[f"n_{s.lower()}"] = np.where(full, (known == s).sum(axis=1), np.nan)
    rank = {"DNP": 0, "LP": 1, "FP": 2, "NL": 3}
    first_, last = out.day1.map(rank), out.day3.map(rank)
    out["trend"] = np.select([~full, out.day1 == "NL", last > first_, last < first_],
                             ["unknown", "new", "better", "worse"], "same")
    out["injury_group"] = d.injury.map(injury_group)
    out["multi_injury"] = d.injury.fillna("").str.contains(r",|/| and ").astype(int)
    out["pos_group"] = d.position.map(POS).fillna("other")
    out["experience"] = (d.season - d.rookie_season).clip(lower=0).fillna(0)
    out["age"] = ((d.gamedate - d.birth).dt.days / 365.25).round(1)
    out["draft_round"] = d.draft_round.fillna(8)              # 8 = undrafted
    out["share_last4"] = d.share_last4
    out["played_last4"] = d.played_last4
    out["played_last"] = d.played_last
    out["share_last"] = d.share_last
    out["share_prev_season"] = d.share_prev_season
    out["no_history"] = d.share_last4.isna().astype(int)
    out["prev_report"] = d.prev_rs.fillna("NONE").replace({"": "NONE"})
    out["streak"] = d.streak.fillna(0)
    r = (d.q_played_before + 4 * 0.66) / (d.q_before + 4)       # shrunk toward the league rate with weight 4
    out["q_record"] = np.log(r / (1 - r))
    out["q_before"] = d.q_before
    out["q_played_before"] = d.q_played_before
    t = (d.t_played + d.t_prev_played + 10 * 0.66) / (d.t_listed + d.t_prev_listed + 10)
    out["team_q_rate"] = np.log(t / (1 - t))
    t = (d.l_played + d.l_prev_played + 20 * LIST_RATE) / (d.l_listed + d.l_prev_listed + 20)
    out["team_list_rate"] = np.log(t / (1 - t))
    # his own record: on the practice report, and after weeks ending in no practice (shrunk toward the league)
    r = (d.list_played_before + 5 * LIST_RATE) / (d.list_before + 5)
    out["list_rec"] = np.log(r / (1 - r))
    out["list_before"] = d.list_before
    out["list_played_before"] = d.list_played_before
    r = (d.dnp_played_before + 3 * DNP_RATE) / (d.dnp_before + 3)
    out["dnp_rec"] = np.log(r / (1 - r))
    out["dnp_before"] = d.dnp_before
    out["dnp_played_before"] = d.dnp_played_before
    out["rest_before"] = d.rest_before
    # each practice day as reported (NL: not on that day's report), for the models used before game statuses
    for i, c in enumerate(("p1", "p2", "p3"), 1):
        out[f"r{i}"] = d[c].where(d[c].isin(["DNP", "LP", "FP"]), "NL")
    out["team_days"] = d.team_days.fillna(0)
    out["home"] = d.home
    out["postseason"] = (d.game_type != "REG").astype(int)
    out["weekday"] = d.weekday.map({"Thursday": "Thu", "Monday": "Mon", "Sunday": "Sun", "Saturday": "Sat"}).fillna("Other")
    out["rest"] = d.rest
    out["after_bye"] = (d.rest >= 12).astype(int)
    out["short_week"] = (d.rest <= 5).astype(int)
    out["spread"] = d.spread
    out["total_line"] = d.total_line
    out["div_game"] = d.div_game
    out["dome"] = d.roof.isin(["dome", "closed"]).astype(int)
    out["team_game_no"] = d.team_game_no
    out["injury"] = d.injury
    out["position"] = d.position
    return out[out.season >= first].sort_values(["season", "week", "team", "player"]).reset_index(drop=True)
