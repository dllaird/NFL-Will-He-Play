"""The site's models for each point in the week: selection, tuning, held-out comparison, and the final fits.

    python fit_stage_models.py               (after model_table.py) every stage
    python fit_stage_models.py day3 cleared  just those, keeping the others' results

Stages (willheplay/model.py STAGES):
  day1   after the club's first practice report: everyone on it (data/practice_table.csv, listed on day 1)
  day2   after the second report: everyone on either of the first two (data/practice_table.csv)
  final  once game statuses are out: Questionable / Doubtful listings (data/model_table.csv)
  day3, cleared   for the Modeller tab's other combinations: all three practice days with no game status yet
         (everyone on any of the reports), and players given no game status (data/practice_table.csv)
The early stages are trained on weeks where all three practice days were found, using only the days reported by
then. Thursday-game weeks (Mon/Tue/Wed reports) and Monday-game weeks (Thu/Fri/Sat) are in the data like any
other; the schedule inputs (weekday, rest, short week, after a bye) let the models treat them differently.

Per stage, with seasons split by time (train 2016-2023; test 2024-2025; 2026 so far):
  forward selection of input groups for the spline logistic regression (leave-one-season-out CV log loss, linear
  terms; the stage's practice or game status is always in; stop when the gain is under 0.0005), its penalty, and
  a LightGBM on every group, tuned the same way; the status-only baseline is the historical play rate by the
  practice or game status so far. An ablation refits LightGBM without the inputs added with these models (the
  player's practice-report records, experience x not practising, the club's practice-report play rate).
Then each model is refitted on every labelled season and saved for the site (models/<name>_<stage>.pkl, .json).

  results/stage_metrics.csv, stage_forward_<stage>.csv, stage_tuning_<stage>.csv, stage_summary.json
  models/history_weeks.csv.gz   the history the live board builds its inputs from
"""
import datetime as dt
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from willheplay.model import (ARCHS, KEY_GROUP, LGB, MODELS, STAGE_GROUPS, STAGES, Rates, linear,  # noqa: E402
                              make, reference, save, stage_view)

from nflscrape import DATA, ROOT  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results"
TRAIN, TEST, LATER = range(2016, 2024), (2024, 2025), (2026,)
NEW = ["player_record", "team_listing", "veteran"]
t0 = time.time()


def data(stage):
    if stage == "final":
        d = pd.read_csv(DATA / "model_table.csv")
    else:
        d = pd.read_csv(DATA / "practice_table.csv")
        on = {k: d[k] != "NL" for k in ("r1", "r2", "r3")}
        d = d[{"day1": on["r1"], "day2": on["r1"] | on["r2"], "day3": on["r1"] | on["r2"] | on["r3"],
               "cleared": (d.status == "No status") & (on["r1"] | on["r2"] | on["r3"])}[stage]]
    return stage_view(d.reset_index(drop=True), stage)


def ll(y, p):
    return log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])


def _fold(make_, tr, s):
    a, b = tr[tr.season != s], tr[tr.season == s]
    return s, make_().fit(a, a.played.values).predict_proba(b)[:, 1]


def cv_pred(make_, tr, jobs=-1):
    """Leave-one-season-out predictions on the training seasons."""
    p = pd.Series(np.nan, index=tr.index)
    for s, ps in Parallel(n_jobs=jobs)(delayed(_fold)(make_, tr, s) for s in TRAIN):
        p[tr.season == s] = ps
    return p.values


def metrics(y, p):
    return {"n": len(y), "log_loss": ll(y, p), "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p)}


only = [a for a in sys.argv[1:] if a in STAGES]
summary, rows = {}, []
if only:                                               # keep the other stages' results
    if (OUT / "stage_summary.json").exists():
        summary = {k: v for k, v in json.load(open(OUT / "stage_summary.json")).items() if k not in only}
    if (OUT / "stage_metrics.csv").exists():
        old = pd.read_csv(OUT / "stage_metrics.csv")
        rows = old[~old.stage.isin(only)].to_dict("records")
for stage in only or STAGES:
    d = data(stage)
    tr, te, la = d[d.season.isin(TRAIN)], d[d.season.isin(TEST)], d[d.season.isin(LATER)]
    y = tr.played.values
    print(f"\n== {stage}: train {len(tr):,}  test {len(te):,}  2026 {len(la):,}  played {tr.played.mean():.3f}",
          flush=True)
    groups = STAGE_GROUPS[stage]

    # forward selection (linear terms, C = 1)
    chosen = [KEY_GROUP[stage]]
    best = ll(y, cv_pred(lambda: linear(chosen), tr))
    path = [{"step": 0, "added": chosen[0], "cv_log_loss": best}]
    rest = [g for g in groups if g not in chosen]
    while rest:
        trial = {g: ll(y, cv_pred(lambda g=g: linear(chosen + [g]), tr)) for g in rest}
        g = min(trial, key=trial.get)
        gain = best - trial[g]
        path.append({"step": len(path), "added": g, "cv_log_loss": trial[g], "gain": gain})
        print(f"  forward {len(path) - 1}: +{g:15s} cv {trial[g]:.4f} (gain {gain:.4f})", flush=True)
        if gain < 0.0005:
            break
        chosen.append(g)
        rest.remove(g)
        best = trial[g]
    pd.DataFrame(path).to_csv(OUT / f"stage_forward_{stage}.csv", index=False)

    # tuning
    tune = []
    for C in (0.1, 0.3, 1.0):
        tune.append({"model": "spline", "C": C,
                     "cv_log_loss": ll(y, cv_pred(lambda C=C: linear(chosen, C=C, splines=True), tr))})
    grid = [{"num_leaves": nl, "min_child_samples": mc, "n_estimators": ne, "learning_rate": 0.02}
            for nl in (7, 15) for mc in (50, 100) for ne in (500, 1000)]
    for k in grid:
        tune.append({"model": "lightgbm", **k, "cv_log_loss": ll(y, cv_pred(lambda k=k: LGB(groups, **k), tr, jobs=1))})
    tune = pd.DataFrame(tune)
    tune.to_csv(OUT / f"stage_tuning_{stage}.csv", index=False)
    sp = tune[tune.model == "spline"].sort_values("cv_log_loss").iloc[0]
    lg = tune[tune.model == "lightgbm"].sort_values("cv_log_loss").iloc[0]
    lgb_params = {k: (int(lg[k]) if k != "learning_rate" else float(lg[k]))
                  for k in ("num_leaves", "min_child_samples", "n_estimators", "learning_rate")}
    summary[stage] = {"forward": chosen, "spline": {"C": float(sp.C)}, "lightgbm_groups": groups,
                      "lightgbm": lgb_params, "cv": {"spline": float(sp.cv_log_loss), "lightgbm": float(lg.cv_log_loss)}}
    print(f"  spline C={sp.C} cv {sp.cv_log_loss:.4f}; lightgbm {lgb_params} cv {lg.cv_log_loss:.4f}", flush=True)

    # held-out comparison
    candidates = {n: (lambda n=n: make(n, stage, summary)) for n in ARCHS}
    candidates["lightgbm without the new inputs"] = lambda: LGB([g for g in groups if g not in NEW], **lgb_params)
    for name, mk in candidates.items():
        m = mk().fit(tr, y)
        for split, df in (("test 2024-25", te), ("2026", la)):
            p = m.predict_proba(df)[:, 1]
            r = {"stage": stage, "model": name, "split": split, **metrics(df.played.values, p)}
            sw = (df.short_week == 1).values
            r["short_week_n"] = int(sw.sum())
            r["short_week_log_loss"] = ll(df.played.values[sw], p[sw]) if sw.any() else np.nan
            rows.append(r)
    res = pd.DataFrame(rows)
    print(res[res.stage == stage].drop(columns="stage").round(4).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "stage_metrics.csv", index=False)

    # the site's models: refitted on every labelled season
    ref = reference(d, stage)
    for name in ARCHS:
        m = make(name, stage, summary).fit(d, d.played.values)
        acc = res[(res.stage == stage) & (res.model == name) & (res.split == "test 2024-25")].iloc[0]
        save(m, {"name": name, "label": ARCHS[name], "stage": stage, "fitted": dt.date.today().isoformat(),
                 "rows": len(d), "seasons": [int(d.season.min()), int(d.season.max())],
                 "accuracy": {"held_out_2024_25": {"log_loss": round(float(acc.log_loss), 4),
                                                   "auc": round(float(acc.auc), 4)}},
                 "reference": ref}, name, stage)

json.dump(summary, open(OUT / "stage_summary.json", "w"), indent=1)
pw = pd.read_csv(DATA / "nfl_player_weeks.csv", low_memory=False, dtype={"gsis_id": str})
pw = pw[pw.in_official == 1]
keep = ["season", "week", "game_type", "team", "gsis_id", "player", "position", "injury", "game_status_official",
        "final_practice_official", "played"]
pw[keep].to_csv(MODELS / "history_weeks.csv.gz", index=False)
for f in ("lightgbm", "spline", "status"):          # the single-stage files these replace
    for ext in ("pkl", "json"):
        (MODELS / f"{f}.{ext}").unlink(missing_ok=True)
print(f"\ndone in {time.time() - t0:.0f}s")
