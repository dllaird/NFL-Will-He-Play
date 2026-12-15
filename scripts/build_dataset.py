"""Build the modelling table: one row per player per game week, with daily practice statuses and whether he played.

    python build_dataset.py  ->  data/nfl_player_weeks.csv
                                 data/coverage_team_games.csv, data/coverage_by_season.csv

Sources of daily statuses, best first: this season's team-site pages, article tables, Wayback Machine copies of
team pages, article text lists. Official end-of-week statuses and player IDs come from nflverse (NFL.com data);
"played" means at least one snap in nflverse's snap counts for that game.
"""
import re

import pandas as pd

from nflscrape import DATA, REF

FIRST, LAST = 2015, 2026
DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
KEY = ["season", "week", "team"]


def norm(s):
    s = re.sub(r"[.'’`*]", "", str(s).lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"[^a-z]", "", s)


# ---- 1. every daily status found, long form ------------------------------------------------------------------
parts = []
for f in sorted(DATA.glob("official_practice_*.csv")):
    o = pd.read_csv(f, dtype=str, keep_default_na=False)
    o = o[o.own_site == "1"]
    o["week"] = o.week.str.split("-").str[1]
    o["game_status"] = o.game_status.str.upper().where(o.game_status.str.upper().isin(["OUT", "DOUBTFUL", "QUESTIONABLE"]), "")
    m = o.melt(id_vars=["season", "week", "team", "player", "position", "injury", "game_status"],
               value_vars=DAYS, var_name="day", value_name="status")
    m = m[m.status.isin(["DNP", "LP", "FP"])]
    parts.append(m.assign(source="team_site", prio=0, source_date=""))
for name, src in (("article_practice.csv", "article"), ("wayback_practice.csv", "wayback")):
    if (DATA / name).exists():
        a = pd.read_csv(DATA / name, dtype=str, keep_default_na=False)
        a = a[(a.season != "") & (a.status != "")]
        a = a[a.game_type != ""]
        text = a.team_from == "text"
        a["source"] = src + text.map({True: "_text", False: "_table"}) if src == "article" else src
        a["prio"] = text.map({True: 3, False: 1}) if src == "article" else 2
        parts.append(a.rename(columns={"source_date": "source_date"})[
            ["season", "week", "team", "player", "position", "injury", "game_status", "day", "status", "source",
             "prio", "source_date"]])
d = pd.concat(parts, ignore_index=True)
d["season"] = d.season.astype(int)
d["week"] = d.week.astype(int)
d = d[(d.season >= FIRST) & (d.season <= LAST)]
d["pn"] = d.player.map(norm)
d = d[d.pn != ""]

# ---- 2. official end-of-week lists and player ids ------------------------------------------------------------
nv = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(REF.glob("nflverse_injuries_*.csv"))])
nv["season"] = nv.season.astype(int)
nv["week"] = nv.week.astype(int)
nv = nv[(nv.season >= FIRST) & (nv.season <= LAST)].copy()
nv["team"] = nv.team.replace(FIX)
nv["pn"] = nv.full_name.map(norm)
nv["ini"] = (nv.first_name.str[:1] + nv.last_name).map(norm)
nv = nv.drop_duplicates(KEY + ["gsis_id"])
PM = {"Full Participation in Practice": "FP", "Limited Participation in Practice": "LP",
      "Did Not Participate In Practice": "DNP"}
nv["final_practice_official"] = nv.practice_status.map(lambda x: PM.get(x, ""))
nv["game_status_official"] = nv.report_status.str.upper()
nv["ln"] = nv.last_name.map(norm)
lists = {k: list(zip(v.pn, v.ini, v.gsis_id, v.ln)) for k, v in nv.groupby(KEY)}


def find_id(season, week, team, pn, last, nickname=True):
    """Match a scraped name to that week's official list: full name, then containment, then 'D. Bowe' style,
    then a nickname ('Hollywood Brown' = Marquise Brown) when only one listed player has that last name."""
    lst = lists.get((season, week, team), [])
    for n, ini, gid, ln in lst:
        if n == pn:
            return gid
    for n, ini, gid, ln in lst:
        if len(n) > 5 and (n in pn or pn in n):
            return gid
    for n, ini, gid, ln in lst:
        if ini == pn:
            return gid
    same = [gid for n, ini, gid, ln in lst if ln and ln == last] if nickname else []
    return same[0] if len(same) == 1 else ""


# players missing from that week's official list (dropped from the report before the final one, say) are
# looked up by name in the nflverse player table, when the name is unique among players of that era
pl = pd.read_csv(REF / "nflverse_players.csv", dtype=str, keep_default_na=False,
                 usecols=["gsis_id", "display_name", "last_season", "pfr_id"])
era = pl[(pl.gsis_id != "") & (pd.to_numeric(pl.last_season, errors="coerce") >= FIRST - 1)].copy()
era["pn"] = era.display_name.map(norm)
by_name_id = era.drop_duplicates("pn", keep=False).set_index("pn").gsis_id.to_dict()

d["last"] = d.player.map(lambda s: norm(re.sub(r"(?i)[\s,]+(jr|sr|ii|iii|iv)\.?$", "", s.strip()).split(" ")[-1]))
# A page lists both clubs, and now and then a player is read under the wrong one. If he is not on that club's
# official list for the week but is on the opponent's, he belongs to the opponent.
sched_ = pd.read_csv(REF / "nflverse_games.csv")
opp = {}
for r in sched_.itertuples():
    h, a_ = FIX.get(r.home_team, r.home_team), FIX.get(r.away_team, r.away_team)
    opp[(r.season, r.week, h)], opp[(r.season, r.week, a_)] = a_, h
u = d[KEY + ["pn", "last"]].drop_duplicates(KEY + ["pn"])
other = [opp.get((r.season, r.week, r.team), "") for r in u.itertuples()]
u["team_fixed"] = [o if o and not find_id(r.season, r.week, r.team, r.pn, r.last)
                   and find_id(r.season, r.week, o, r.pn, r.last, nickname=False) else r.team
                   for r, o in zip(u.itertuples(), other)]
d = d.merge(u[KEY + ["pn", "team_fixed"]], on=KEY + ["pn"])
print("status rows moved to the opponent club:", int((d.team != d.team_fixed).sum()), "of", len(d))
d["team"] = d.pop("team_fixed")
u = d[KEY + ["pn", "last"]].drop_duplicates(KEY + ["pn"])
u["gsis_id"] = [find_id(*r) or by_name_id.get(r[3], "") for r in u.itertuples(index=False)]
u = u.drop(columns="last")
d = d.merge(u, on=KEY + ["pn"])
d["pid"] = d.gsis_id.where(d.gsis_id != "", "name:" + d.pn)
# Some archived pages carry a different club's report (a stale or misfiled copy). A row is foreign when the
# player is officially listed that week by another club and not by this one. Drop foreign rows, and drop a
# whole page when foreign rows are at least as many as rows for this club's own listed players.
own = set(zip(nv.season, nv.week, nv.team, nv.gsis_id))
anyc = set(zip(nv.season, nv.week, nv.gsis_id))
d["_own"] = [k in own for k in zip(d.season, d.week, d.team, d.gsis_id)]
d["_foreign"] = [(g_ != "") and not o and (s, w, g_) in anyc for s, w, g_, o in zip(d.season, d.week, d.gsis_id, d._own)]
page = d.groupby(KEY + ["source", "source_date"])[["_own", "_foreign"]].transform("sum")
bad_page = page._foreign >= page._own.clip(lower=1)
print("rows from pages carrying another club's report:", int(bad_page.sum()), "| other foreign rows:",
      int((d._foreign & ~bad_page).sum()))
d = d[~bad_page & ~d._foreign].drop(columns=["_own", "_foreign"])

# ---- 3. one status per player-day (best source wins), then the three practice days in order ------------------
d = d.sort_values(["prio", "source_date"], ascending=[True, False]).drop_duplicates(KEY + ["pid", "day"])
games = pd.read_csv(REF / "nflverse_games.csv")
games = games[(games.season >= FIRST) & (games.season <= LAST)]
g = pd.concat([
    games.assign(team=games.home_team, opponent=games.away_team, home=1),
    games.assign(team=games.away_team, opponent=games.home_team, home=0)])[
    ["season", "week", "game_type", "gameday", "team", "opponent", "home", "result"]]
g["team"] = g.team.replace(FIX)
g["opponent"] = g.opponent.replace(FIX)
g["gd"] = pd.to_datetime(g.gameday).dt.weekday
d = d.merge(g[KEY + ["gd"]], on=KEY)
d["before"] = (d.gd - d.day.map(DAYS.index)) % 7           # days before the game
d = d[d.before.between(1, 6)]
# the team's practice days that week = the (up to) three days most players have a status for
cnt = d.groupby(KEY + ["day", "before"]).size().rename("n").reset_index()
cnt = cnt.sort_values("n", ascending=False).groupby(KEY).head(3)
cnt = cnt.sort_values(KEY + ["before"], ascending=[True, True, True, False])
cnt["slot"] = cnt.groupby(KEY).cumcount() + 1               # 1 = earliest practice of the week
tdays = cnt.groupby(KEY).agg(practice_days=("day", "/".join), team_days=("day", "size")).reset_index()
d = d.merge(cnt[KEY + ["day", "slot"]], on=KEY + ["day"])
wide = d.pivot_table(index=KEY + ["pid"], columns="slot", values="status", aggfunc="first").reindex(columns=[1, 2, 3])
wide.columns = ["p1", "p2", "p3"]
first = d.sort_values("prio").groupby(KEY + ["pid"]).agg(
    gsis_id=("gsis_id", "first"), player_scraped=("player", "first"), position_scraped=("position", "first"),
    injury_scraped=("injury", "first"), game_status_scraped=("game_status", lambda s: next((x for x in s if x), "")),
    daily_source=("source", lambda s: "/".join(sorted(set(s)))))
daily = wide.join(first).reset_index().merge(tdays, on=KEY)
daily[["p1", "p2", "p3"]] = daily[["p1", "p2", "p3"]].fillna("")
# a team with only two days found has them in p1/p2 by order, which may really be days 2 and 3: flag via team_days
daily["n_days"] = (daily[["p1", "p2", "p3"]] != "").sum(axis=1)

# ---- 4. join with the official lists --------------------------------------------------------------------------
off = nv[KEY + ["gsis_id", "full_name", "position", "report_primary_injury", "practice_primary_injury",
                "final_practice_official", "game_status_official"]]
m = daily.merge(off, on=KEY + ["gsis_id"], how="outer", indicator=True)
m["in_official"] = (m._merge != "left_only").astype(int)
m["player"] = m.full_name.fillna("").where(m.full_name.fillna("") != "", m.player_scraped)
m["position"] = m.position.fillna("").where(m.position.fillna("") != "", m.position_scraped)
m["injury"] = m.report_primary_injury.fillna("")
m["injury"] = m.injury.where(m.injury != "", m.practice_primary_injury.fillna(""))
m["injury"] = m.injury.where(m.injury != "", m.injury_scraped.fillna(""))
for c in ["p1", "p2", "p3", "daily_source", "game_status_scraped", "final_practice_official", "game_status_official",
          "gsis_id"]:
    m[c] = m[c].fillna("")
m["n_days"] = m.n_days.fillna(0).astype(int)
m = m.drop(columns=["practice_days", "team_days"]).merge(tdays, on=KEY, how="left")
m["team_days"] = m.team_days.fillna(0).astype(int)
m["practice_days"] = m.practice_days.fillna("")
m = m.merge(g.drop(columns="gd"), on=KEY, how="inner")

# ---- 5. did he play? --------------------------------------------------------------------------------------------
sc = pd.concat([pd.read_csv(f) for f in sorted(REF.glob("nflverse_snap_counts_*.csv"))])
sc["team"] = sc.team.replace(FIX)
sc["pn"] = sc.player.map(norm)
sc = sc.rename(columns={"offense_snaps": "snaps_off", "defense_snaps": "snaps_def", "st_snaps": "snaps_st"})
snap_cols = ["snaps_off", "snaps_def", "snaps_st"]
pfr = dict(zip(pl.gsis_id, pl.pfr_id))
m["pfr_id"] = m.gsis_id.map(pfr).fillna("")
by_id = sc.drop_duplicates(KEY + ["pfr_player_id"]).set_index(KEY + ["pfr_player_id"])[snap_cols]
by_name = sc.drop_duplicates(KEY + ["pn"]).set_index(KEY + ["pn"])[snap_cols]
m["pn"] = m.player.map(norm)
a = m.join(by_id, on=KEY + ["pfr_id"])
b = m.join(by_name, on=KEY + ["pn"])
hit_id = a.snaps_off.notna() & (m.pfr_id != "")
hit_nm = b.snaps_off.notna()
for c in snap_cols:
    m[c] = a[c].where(hit_id, b[c]).fillna(0).astype(int)
m["played_match"] = "none"
m.loc[hit_nm, "played_match"] = "name"
m.loc[hit_id, "played_match"] = "id"
has_snaps = set(map(tuple, sc[KEY].drop_duplicates().values))
known = pd.Series([k in has_snaps for k in zip(m.season, m.week, m.team)], index=m.index)
# no label when the game has no snap counts yet, or the player could not be identified at all
known &= (m.gsis_id != "") | hit_nm
m["played"] = ((m[snap_cols].sum(axis=1) > 0).astype(int)).astype("Int64").where(known)

cols = ["season", "week", "game_type", "gameday", "team", "opponent", "home", "gsis_id", "player", "position",
        "injury", "practice_days", "p1", "p2", "p3", "n_days", "team_days", "daily_source", "game_status_official",
        "game_status_scraped", "final_practice_official", "in_official", "played", "snaps_off", "snaps_def",
        "snaps_st", "played_match"]
m = m[cols].sort_values(["season", "week", "team", "player"])
m.to_csv(DATA / "nfl_player_weeks.csv", index=False)

# ---- 6. coverage ------------------------------------------------------------------------------------------------
played_games = g[g.result.notna()][KEY + ["game_type"]].merge(tdays, on=KEY, how="left")
played_games["team_days"] = played_games.team_days.fillna(0).astype(int)
src = m[m.n_days > 0].groupby(KEY).daily_source.agg(lambda s: "/".join(sorted(set("/".join(s).split("/")))))
played_games = played_games.join(src, on=KEY)
played_games.to_csv(DATA / "coverage_team_games.csv", index=False)
m["qd"] = m.game_status_official.isin(["QUESTIONABLE", "DOUBTFUL"])
full = m.team_days >= 3
cov = pd.DataFrame({
    "team_games": played_games.groupby("season").size(),
    "with_3_days": played_games[played_games.team_days >= 3].groupby("season").size(),
    "official_QD_listings": m[m.qd].groupby("season").size(),
    # the player's team has all three days and he was found on at least one (blank = not listed that day)
    "QD_with_3_days": m[m.qd & full & (m.n_days >= 1)].groupby("season").size(),
    "QD_listed_all_3_days": m[m.qd & (m.n_days >= 3)].groupby("season").size(),
    "QD_with_3_days_and_label": m[m.qd & full & (m.n_days >= 1) & m.played.notna()].groupby("season").size(),
}).fillna(0).astype(int)
cov["pct_team_games"] = (100 * cov.with_3_days / cov.team_games).round(0).astype(int)
cov["pct_QD"] = (100 * cov.QD_with_3_days / cov.official_QD_listings).round(0).astype(int)
cov.to_csv(DATA / "coverage_by_season.csv")
print(len(m), "player-weeks ->", DATA / "nfl_player_weeks.csv")
print(cov.to_string())
chk = m[full & (m.n_days >= 3) & (m.final_practice_official != "")]
print("\nlast practice day agrees with the official record:", round(100 * (chk.p3 == chk.final_practice_official).mean(), 1),
      "% of", len(chk))
chk = chk.assign(ok=chk.p3 == chk.final_practice_official, src=chk.daily_source.str.split("/").str[0])
print(chk.groupby("src").ok.agg(["mean", "size"]).round(3).to_string())
lab = m[m.played.notna() & (m.in_official == 1)]
print("\nplayed rate by official game status (all official player-weeks with a label):")
print(lab.assign(status=lab.game_status_official.replace("", "(none)")).groupby("status").played.agg(["mean", "size"]).round(3).to_string())
print("\nhow the played label was matched:", m[m.played.notna()].played_match.value_counts().to_dict())
