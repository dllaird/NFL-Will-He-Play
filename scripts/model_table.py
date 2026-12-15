"""Build the modelling table: one row per Questionable or Doubtful listing, with every input known before kickoff.

    python model_table.py  ->  data/model_table.csv, data/practice_table.csv

Population: players given an official game status of Questionable or Doubtful, 2016 onward (in 2016 the NFL
dropped Probable and redefined Questionable, so earlier seasons mean something else and only feed the history
inputs). Target: `played` (at least one snap, from nflverse snap counts). The inputs are described in
willheplay/features.py, which the live board uses too.

    ->  data/practice_table.csv: every practice-report listing (any game status) in weeks with all three practice
        days found, for the models used earlier in the week
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from willheplay.features import table  # noqa: E402

from nflscrape import DATA, REF  # noqa: E402


def reference() -> dict:
    return {
        "games": pd.read_csv(REF / "nflverse_games.csv"),
        "players": pd.read_csv(REF / "nflverse_players.csv", dtype=str, keep_default_na=False),
        "snap_counts": pd.concat([pd.read_csv(f) for f in sorted(REF.glob("nflverse_snap_counts_*.csv"))]),
        "injuries": pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False)
                               for f in sorted(REF.glob("nflverse_injuries_*.csv"))]),
    }


if __name__ == "__main__":
    pw = pd.read_csv(DATA / "nfl_player_weeks.csv", low_memory=False, dtype={"gsis_id": str})
    pw = pw[pw.in_official == 1]                 # everyone on an official practice or game report
    ref = reference()
    out = table(pw, ref)
    out.to_csv(DATA / "model_table.csv", index=False)
    print(len(out), "Q/D listings;", out.groupby("season").size().to_dict())
    print("missing values:", {c: int(v) for c, v in out.isna().sum().items() if v})
    # every practice-report listing in a week with all three practice days found: the models used before
    # game statuses are out (after the first and the second practice report)
    pr = table(pw, ref, population="listed")
    pr = pr[pr.team_days >= 3]
    pr.to_csv(DATA / "practice_table.csv", index=False)
    print(len(pr), "practice-report listings in full weeks;", pr.groupby("season").size().to_dict())
