"""Integrity checks on the built data. Exits non-zero if a hard check fails.

    python check_data.py
"""
import sys

import pandas as pd

from nflscrape import DATA, REF

FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
fails, notes = [], []


def check(ok, msg, hard=True):
    print(("PASS " if ok else ("FAIL " if hard else "WARN ")) + msg)
    if not ok:
        (fails if hard else notes).append(msg)


pw = pd.read_csv(DATA / "nfl_player_weeks.csv", low_memory=False, dtype={"gsis_id": str})
mt = pd.read_csv(DATA / "model_table.csv")

# --- player-weeks ---
off = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(REF.glob("nflverse_injuries_*.csv"))])
off["season"] = off.season.astype(int)
off = off[off.season.between(2015, 2026)]
off["team"] = off.team.replace(FIX)
k = set(zip(off.season, off.week.astype(int), off.team, off.gsis_id))
have = set(zip(pw.season, pw.week, pw.team, pw.gsis_id))
miss = len(k - have)
check(miss / len(k) < 0.002, f"official listings present in the table: {len(k) - miss:,} of {len(k):,}")
ids = pw[pw.gsis_id.notna()]
dup = ids.duplicated(["season", "week", "game_type", "gsis_id"], keep=False)
check(dup.mean() < 0.002, f"player listed for two clubs in the same week: {dup.sum()} rows ({dup.mean():.2%})")
for c in ("p1", "p2", "p3"):
    bad = ~pw[c].isna() & ~pw[c].isin(["DNP", "LP", "FP"])
    check(bad.sum() == 0, f"{c} holds only DNP / LP / FP ({bad.sum()} other values)")
fw = pw[(pw.team_days >= 3) & pw.final_practice_official.isin(["DNP", "LP", "FP"]) & (pw.n_days > 0)]
both = fw[fw.p3.notna()]
agree = (both.p3 == both.final_practice_official).mean()
check(agree > 0.98, f"scraped last practice day agrees with the official final status: {agree:.1%} of {len(both):,}")
gap = fw.p3.isna().mean()
check(gap < 0.10, f"player missing from the scraped last day though officially listed: {gap:.1%} of {len(fw):,} "
      "(model_table.py fills these from the official status)", hard=False)
check(pw.played.isna().mean() < 0.01, f"rows without a played label: {pw.played.isna().sum()} ({pw.played.isna().mean():.2%})")
outp = pw[pw.game_status_official == "OUT"].played.mean()
check(outp < 0.01, f"players ruled Out who show snaps: {outp:.2%}")
check(pw.groupby("season").size().min() > 3000, "every season has player-weeks: "
      + str(pw.groupby("season").size().to_dict()))

# --- model table ---
check(mt.played.isin([0, 1]).all(), "model target is 0/1 with no gaps")
check(mt.status.isin(["Questionable", "Doubtful"]).all(), "model population is Questionable / Doubtful only")
check(mt.duplicated(["season", "week", "team", "gsis_id"]).sum() == 0, "one model row per player-game")
for c in ("share_last4", "share_last", "share_prev_season"):
    v = mt[c].dropna()
    check(v.between(0, 1).all(), f"{c} within 0..1")
o = mt[mt.prev_report == "OUT"]
check(o.played_last.fillna(0).mean() < 0.01, "history uses earlier games only: players Out last week show no snaps last week")
w1 = mt[mt.team_game_no == 1]
check(w1.share_last4.isna().all(), "history uses earlier games only: no in-season snap history in a team's first game")
fw = mt[mt.full_week == 1]
check((fw.day3 != "unknown").all() and (mt[mt.full_week == 0].day3 == "unknown").all(),
      "daily practice inputs only set for full practice weeks")
cov = mt[mt.season.between(2016, 2025)].full_week.mean()
check(cov > 0.5, f"Questionable / Doubtful listings 2016-2025 with a full practice week: {cov:.1%}", hard=False)
print(f"\n{len(fails)} failed, {len(notes)} warnings")
sys.exit(1 if fails else 0)
