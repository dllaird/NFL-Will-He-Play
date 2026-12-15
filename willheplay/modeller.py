"""The Modeller tab: every rostered player's chance of playing under each combination of practice days and game
status, so the page can look them up with no server to run the models (the hosted site is static files).

A combination is three practice days (D DNP, L LP, F FP, N not on that day's report, - not reported yet) and a
game status (- not out yet, Q Questionable, D Doubtful, O Out, C no status). key() reduces the 125 x 5 entries to
the 283 the models can tell apart, and the page reduces what is entered the same way (web/src/modeller.tsx):

  status not out yet    the practice days so far (a day left blank before a later one counts as not listed):
                        the first, second or third practice-report models; nothing on any report: the no-status model
  Questionable/Doubtful the game-status model, with the daily statuses when all three days are filled in, else only
                        the last day entered
  no status             the no-status model (days left blank count as not listed)
  Out                   the historical rate (players ruled Out almost never play)

The inputs other than these (snap history, records, schedule, ...) are the player's own for this week.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .model import available, load, predict, stage_view

DAY = {"D": "DNP", "L": "LP", "F": "FP", "N": "NL"}
GAME = {"Q": "Questionable", "D": "Doubtful", "C": "No status", "O": "Out"}
RANK = {"DNP": 0, "LP": 1, "FP": 2, "NL": 3}


def key(days: str, status: str) -> str:
    """The canonical combination for three days ('DL-') and a status ('-', 'Q', 'D', 'O', 'C')."""
    if status == "O":
        return "O"
    t = days.rstrip("-").replace("-", "N")
    if status in ("Q", "D"):
        return f"{t}|{status}" if len(t) == 3 else f"_{t[-1] if t else 'N'}|{status}"
    if status == "C":
        return f"{t.ljust(3, 'N')}|C"
    return f"{t}|-" if t.strip("N") else "|-"


KEYS = sorted({key("".join(d), s) for d in itertools.product("-DLFN", repeat=3) for s in "-QDCO"})


def _variant(base: pd.DataFrame, k: str) -> tuple[str, pd.DataFrame]:
    """The players' inputs under combination k, and the stage whose models score it."""
    d = base.copy()
    days, st = k.split("|")
    if st in ("Q", "D"):
        d["status"] = GAME[st]
        if len(days) == 3:
            full = [DAY[c] for c in days]
            for i, v in enumerate(full, 1):
                d[f"day{i}"] = v
            d["full_week"] = 1
            for s in RANK:
                d[f"n_{s.lower()}"] = full.count(s)
            first, last = RANK[full[0]], RANK[full[2]]
            d["trend"] = ("new" if full[0] == "NL" else "better" if last > first else "worse" if last < first
                          else "same")
            fin = full[2]
        else:                                          # '_L': only the last day entered
            for i in (1, 2, 3):
                d[f"day{i}"] = "unknown"
            d["full_week"] = 0
            for s in RANK:
                d[f"n_{s.lower()}"] = np.nan
            d["trend"] = "unknown"
            fin = DAY[days[1]]
        d["final_practice"] = fin if fin != "NL" else "none"
        return "final", d
    t = days.ljust(3, "N") if st == "C" or not days else days
    for i, c in enumerate(t.ljust(3, "N"), 1):
        d[f"r{i}"] = DAY[c]
    d["status"] = "No status"
    if st == "C" or not days:
        return "cleared", d
    return f"day{len(days)}", d


def build(x: pd.DataFrame, out_rate: float) -> dict[str, dict]:
    """{team: {gsis_id: {model: [chance per KEYS, per mille]}}} for this week's rows of features.table `x`."""
    names = available()
    if not len(x) or not names:
        return {}
    base = x.reset_index(drop=True)
    chance = {n: np.full((len(base), len(KEYS)), np.nan) for n in names}
    by_stage: dict[str, list] = {}
    for j, k in enumerate(KEYS):
        if k == "O":
            for n in names:
                chance[n][:, j] = out_rate
            continue
        stage, d = _variant(base, k)
        by_stage.setdefault(stage, []).append((j, d))
    for stage, parts in by_stage.items():
        big = stage_view(pd.concat([d for _, d in parts], ignore_index=True), stage)
        for n in names:
            p = predict(load(n, stage), big).reshape(len(parts), len(base))
            for (j, _), row in zip(parts, p):
                chance[n][:, j] = row
    out: dict[str, dict] = {}
    for i, r in base.iterrows():
        out.setdefault(r.team, {})[r.gsis_id] = {n: np.rint(chance[n][i] * 1000).astype(int).tolist() for n in names}
    return out
