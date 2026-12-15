"""The models: input groups, model classes, the three fitted for the site, and the "why" sentences.

scripts/fit_models.py compares model types with these classes; scripts/fit_site_models.py fits the site's three
(ARCHS) on every labelled season and saves them to models/<name>.pkl with models/<name>.json (held-out accuracy
and the reference values used by explain()).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

MODELS = Path(__file__).resolve().parents[1] / "models"
DEFAULT = "lightgbm"
ARCHS = {"lightgbm": "LightGBM", "spline": "Spline logistic", "status": "Status only"}
# When in the week a model is used: after the club's first practice report, after its second, and once game
# statuses are out (Questionable / Doubtful players only).
STAGES = {"day1": "after the first practice report", "day2": "after the second practice report",
          "final": "once the game status is out",
          # used by the Modeller tab for the remaining combinations
          "day3": "after the third practice report, no game status yet",
          "cleared": "given no game status"}
BOARD_STAGES = ["day1", "day2", "final"]

GROUPS = {
    "status": ["status"],
    "final_practice": ["final_practice"],
    "daily_practice": ["day1", "day2", "day3", "full_week"],
    "practice_trend": ["trend", "n_dnp", "n_lp", "n_fp", "n_nl"],
    "injury": ["injury_group", "multi_injury"],
    "position": ["pos_group"],
    "snap_history": ["share_last4", "played_last4", "share_last", "share_prev_season", "no_history"],
    "played_last": ["played_last"],
    "prev_report": ["prev_report"],
    "streak": ["streak"],
    "q_record": ["q_record", "q_before"],
    "team_tendency": ["team_q_rate"],
    "background": ["experience", "age", "draft_round"],
    "schedule": ["home", "postseason", "weekday", "rest", "after_bye", "short_week", "team_game_no"],
    "betting_line": ["spread", "total_line"],
    "venue": ["dome", "div_game"],
    # added with the practice-stage models
    "practice_day1": ["s_day1"],
    "practice_day2": ["s_day1", "s_day2", "s_trend"],
    "practice_day3": ["s_day1", "s_day2", "s_day3", "s_trend"],
    "player_record": ["list_rec", "list_before", "dnp_rec", "dnp_before", "rest_before"],
    "team_listing": ["team_list_rate"],
    "veteran": ["exp_dnp", "exp_rest"],
}
# the 16 groups compared in scripts/fit_models.py
ORIGINAL = ["status", "final_practice", "daily_practice", "practice_trend", "injury", "position", "snap_history",
            "played_last", "prev_report", "streak", "q_record", "team_tendency", "background", "schedule",
            "betting_line", "venue"]
COMMON = ["injury", "position", "snap_history", "played_last", "prev_report", "streak", "q_record", "team_tendency",
          "team_listing", "player_record", "veteran", "background", "schedule", "betting_line", "venue"]
STAGE_GROUPS = {
    "day1": ["practice_day1"] + COMMON,
    "day2": ["practice_day2"] + COMMON,
    "final": ["status", "final_practice", "daily_practice", "practice_trend"] + COMMON,
    "day3": ["practice_day3"] + COMMON,
    "cleared": ["practice_day3"] + COMMON,
}
KEY_GROUP = {"day1": "practice_day1", "day2": "practice_day2", "final": "status", "day3": "practice_day3",
             "cleared": "practice_day3"}   # always in a model
# what the status-only model and the explanations group players by
KEY_COLUMN = {"day1": "s_last", "day2": "s_last", "final": "status", "day3": "s_last", "cleared": "s_last"}
CAT = {"status", "final_practice", "day1", "day2", "day3", "trend", "injury_group", "pos_group", "prev_report",
       "weekday", "s_day1", "s_day2", "s_day3", "s_trend", "s_last"}
SPLINE = {"share_last4", "share_prev_season", "q_record", "team_q_rate", "streak", "age", "experience", "spread",
          "total_line", "rest", "team_game_no", "share_last", "list_rec", "dnp_rec", "team_list_rate", "exp_dnp",
          "exp_rest"}


def stage_view(d: pd.DataFrame, stage: str) -> pd.DataFrame:
    """The inputs as they stand at `stage` (features.table's output): the practice days reported so far, the
    latest of them, and experience x not practising / x a rest day (veterans are often given a day off)."""
    d = d.copy()
    rank = {"DNP": 0, "LP": 1, "FP": 2, "NL": 3}
    if stage == "final":
        d["s_last"] = d.final_practice
    else:
        n = {"day1": 1, "day2": 2}.get(stage, 3)      # practice days known
        d["s_day1"] = d.r1
        d["s_day2"] = d.r2 if n >= 2 else "unknown"
        d["s_day3"] = d.r3 if n >= 3 else "unknown"
        last = d[f"r{n}"]
        d["s_last"] = last
        a, b = d.r1.map(rank), last.map(rank)
        d["s_trend"] = np.select([np.full(len(d), n == 1), d.r1 == "NL", b == 3, b > a, b < a],
                                 ["unknown", "new", "off", "better", "worse"], "same")
    d["exp_dnp"] = d.experience * (d.s_last == "DNP")
    d["exp_rest"] = d.experience * (d.injury_group == "not_injury")
    return d


def cols(groups):
    return [c for g in groups for c in GROUPS[g]]


# ---- model classes ----------------------------------------------------------------------------------------------
def linear(groups, C=1.0, penalty="l2", splines=False):
    """Logistic regression: categoricals one-hot, numbers standardised (or as cubic splines)."""
    c = cols(groups)
    cat = [x for x in c if x in CAT]
    num = [x for x in c if x not in CAT]
    parts = [("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat)] if cat else []
    sp = [x for x in num if splines and x in SPLINE]
    lin = [x for x in num if x not in sp]
    if lin:
        parts.append(("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), lin))
    if sp:
        parts.append(("spl", make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=4, degree=3),
                                           StandardScaler()), sp))
    solver = "saga" if penalty == "l1" else "lbfgs"
    return make_pipeline(ColumnTransformer(parts), LogisticRegression(C=C, penalty=penalty, solver=solver,
                                                                       max_iter=5000))


class LGB:
    """LightGBM on raw columns (categoricals as pandas categories, missing values left as they are)."""

    def __init__(self, groups, **params):
        self.c = cols(groups)
        self.params = {"objective": "binary", "verbose": -1, "n_estimators": 300, "learning_rate": 0.03,
                       "num_leaves": 15, "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
                       "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": 7, **params}

    def _x(self, df):
        x = df[self.c].copy()
        for c in self.c:
            if c in CAT:
                x[c] = pd.Categorical(x[c], categories=self.levels[c])
        return x

    def fit(self, df, y, sample_weight=None):
        self.levels = {c: sorted(df[c].dropna().unique()) for c in self.c if c in CAT}
        self.m = lgb.LGBMClassifier(**self.params).fit(self._x(df), y, sample_weight=sample_weight)
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(self._x(df))


class Dense:
    """Wraps an sklearn estimator that needs a numeric design matrix (random forest, neural network)."""

    def __init__(self, groups, est, scale=True):
        self.c = cols(groups)
        self.est = est
        cat = [x for x in self.c if x in CAT]
        num = [x for x in self.c if x not in CAT]
        steps = [SimpleImputer(strategy="median", add_indicator=True)] + ([StandardScaler()] if scale else [])
        self.pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat),
                                      ("num", make_pipeline(*steps), num)])

    def fit(self, df, y):
        self.m = make_pipeline(self.pre, self.est).fit(df[self.c], y)
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(df[self.c])


class Rates:
    """Historical play rate for each combination of the given columns (the baselines)."""

    def __init__(self, groups):
        self.c = cols(groups)

    def fit(self, df, y, sample_weight=None):
        w = np.ones(len(y)) if sample_weight is None else sample_weight
        keys = [df[c] for c in self.c]
        ws = pd.Series(w * y, index=df.index).groupby(keys).sum()
        wn = pd.Series(w, index=df.index).groupby(keys).sum()
        self.base = float((w * y).sum() / w.sum())
        self.rate = (ws + 2 * self.base) / (wn + 2)
        return self

    def predict_proba(self, df):
        idx = pd.MultiIndex.from_frame(df[self.c]) if len(self.c) > 1 else df[self.c[0]]
        p = self.rate.reindex(idx).fillna(self.base).values
        return np.column_stack([1 - p, p])


# ---- the site's models ------------------------------------------------------------------------------------------
def make(name: str, stage: str, summary: dict):
    """An unfitted site model for a stage, set up as chosen in results/stage_summary.json
    (scripts/fit_stage_models.py)."""
    t = summary[stage]
    if name == "lightgbm":
        return LGB(t["lightgbm_groups"], **t["lightgbm"])
    if name == "spline":
        return linear(t["forward"], splines=True, **t["spline"])
    if name == "status":
        return Rates([KEY_GROUP[stage]] if stage != "final" else ["status"])
    raise ValueError(name)


def save(model, meta: dict, name: str, stage: str) -> None:
    MODELS.mkdir(exist_ok=True)
    with open(MODELS / f"{name}_{stage}.pkl", "wb") as f:
        pickle.dump(model, f)
    (MODELS / f"{name}_{stage}.json").write_text(json.dumps(meta, indent=1, default=str))


def available() -> list[str]:
    """Models fitted for every stage."""
    return [n for n in ARCHS if all((MODELS / f"{n}_{s}.pkl").exists() for s in STAGES)]


_cache: dict = {}


def load(name: str, stage: str):
    if (name, stage) not in _cache:
        with open(MODELS / f"{name}_{stage}.pkl", "rb") as f:
            _cache[(name, stage)] = pickle.load(f)
    return _cache[(name, stage)]


def load_meta(name: str, stage: str) -> dict:
    p = MODELS / f"{name}_{stage}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def predict(model, d: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(d)[:, 1]


# ---- explanations -----------------------------------------------------------------------------------------------
# A player's factor effect is how far his chance moves (log-odds) when that factor's inputs are set to the value
# typical of training listings with the same key (game status, or latest practice status before statuses are out).
_COMMON_FACTORS = {
    "snaps": ["share_last4", "played_last4", "share_last", "share_prev_season", "no_history", "played_last"],
    "record": ["q_record", "q_before"],
    "listing_record": ["list_rec", "list_before", "dnp_rec", "dnp_before", "rest_before"],
    "veteran": ["exp_dnp", "exp_rest", "experience", "age", "draft_round"],
    "team": ["team_q_rate", "team_list_rate"],
    "last_week": ["prev_report", "streak"],
    "injury": ["injury_group", "multi_injury"],
    "position": ["pos_group"],
    "game": ["home", "postseason", "weekday", "rest", "after_bye", "short_week", "team_game_no", "spread",
             "total_line", "dome", "div_game"],
}
FACTORS = {
    "day1": {"practice_week": ["s_day1"], **_COMMON_FACTORS},
    "day2": {"practice_week": ["s_day1", "s_day2", "s_trend"], **_COMMON_FACTORS},
    "day3": {"practice_week": ["s_day1", "s_day2", "s_day3", "s_trend"], **_COMMON_FACTORS},
    "cleared": {"practice_week": ["s_day1", "s_day2", "s_day3", "s_trend"], **_COMMON_FACTORS},
    "final": {"final_practice": ["final_practice"],
              "practice_week": ["day1", "day2", "day3", "full_week", "trend", "n_dnp", "n_lp", "n_fp", "n_nl"],
              **_COMMON_FACTORS},
}
MIN_EFFECT = 0.15     # log-odds; smaller pushes are not worth mentioning
PRACTICE = {"DNP": "did not practice", "LP": "was limited", "FP": "practiced fully", "NL": "was not on the report"}
KEY_WORDS = {"DNP": "did not practice", "LP": "were limited", "FP": "practiced fully",
             "NL": "dropped off the report"}
INJURY_WORDS = {"concussion": "a concussion", "neck": "a neck injury", "illness": "an illness",
                "not_injury": "a non-injury reason", "hamstring": "a hamstring injury",
                "soft_tissue": "a muscle strain", "knee": "a knee injury", "ankle": "an ankle injury",
                "foot": "a foot injury", "upper_limb": "an arm or shoulder injury", "torso": "a back or torso injury",
                "other": "an injury", "unknown": "an unlisted injury"}
POS_WORDS = {"QB": "quarterbacks", "RB": "running backs", "WR": "receivers", "TE": "tight ends",
             "OL": "offensive linemen", "DL": "defensive linemen", "LB": "linebackers", "DB": "defensive backs",
             "ST": "specialists", "other": "players at his position"}


def reference(d: pd.DataFrame, stage: str) -> dict:
    """Per key value: the play rate and the typical value of every factor input in the training rows (d is the
    stage's view, stage_view()). Records' references are no history (shrunk to the league-wide rate)."""
    key = KEY_COLUMN[stage]
    out = {}
    for k, g in d.groupby(key):
        vals = {}
        for cs in FACTORS[stage].values():
            for c in cs:
                v = g[c].dropna()
                vals[c] = (float(v.median()) if v.dtype.kind in "fi" else str(v.mode().iat[0])) if len(v) else None
        vals.update(q_record=float(np.log(0.66 / 0.34)), q_before=0.0, list_rec=float(np.log(0.66 / 0.34)),
                    list_before=0.0, dnp_rec=float(np.log(0.2 / 0.8)), dnp_before=0.0)
        out[str(k)] = {"play_rate": round(float(g.played.mean()), 4), "n": len(g), "values": vals}
    return out


def _lead(stage: str, key: str, avg: float) -> str:
    if stage == "final":
        return f"{key} players play {avg:.0%} of the time."
    when = {"day1": "first practice report", "day2": "second practice report"}.get(stage, "final practice report")
    who = "Players given no game status" if stage == "cleared" else "Players"
    return f"{who} who {KEY_WORDS.get(key, key)} on the {when} play {avg:.0%} of the time."


def _phrase(f: str, r, up: bool) -> str:
    if f == "final_practice":
        return {"DNP": "did not practice on the final day", "LP": "limited on the final day",
                "FP": "practiced fully on the final day"}.get(r.final_practice, "no final practice status")
    if f == "practice_week":
        if hasattr(r, "s_trend") and r.s_trend != "unknown":
            return {"better": "practiced more as the week went on", "worse": "practiced less as the week went on",
                    "new": "added to the report after the first day", "off": "dropped off the latest report"
                    }.get(r.s_trend, f"{PRACTICE[r.s_day1]} every day")
        if hasattr(r, "s_day1") and r.s_day2 == "unknown":
            return f"{PRACTICE[r.s_day1]} on the first day"
        days = [r.day1, r.day2, r.day3]
        if "unknown" in days:
            return "practice week not fully known"
        word = {"better": "practiced more as the week went on", "worse": "practiced less as the week went on",
                "new": "added to the report late in the week"}.get(r.trend, "")
        return word or "practice week: " + ", ".join(PRACTICE[x] for x in days)
    if f == "snaps":
        if pd.isna(r.share_last4):
            return "no recent games for this team" if pd.isna(r.share_prev_season) else \
                f"played {r.share_prev_season:.0%} of snaps last season"
        if r.played_last == 0:
            return f"missed last game; {r.share_last4:.0%} of snaps over his last four"
        return f"played {r.share_last4:.0%} of snaps over his last four games"
    if f == "record":
        n, k = int(r.q_before), int(r.q_played_before)
        return f"has played {k} of {n} games when listed Questionable" if n else "first time listed Questionable"
    if f == "listing_record":
        if r.s_last == "DNP" and r.dnp_before:
            return f"has played {int(r.dnp_played_before)} of {int(r.dnp_before)} games after a week ending without practice"
        if r.rest_before >= 3 and r.injury_group == "not_injury":
            return f"often given rest days ({int(r.rest_before)} before)"
        n, k = int(r.list_before), int(r.list_played_before)
        return f"has played {k} of {n} games when on the practice report" if n else "first time on the practice report"
    if f == "veteran":
        yrs = int(r.experience)
        who = f"a {yrs}-year veteran" if yrs >= 5 else ("a rookie" if yrs == 0 else f"in his year {yrs + 1}")
        if r.injury_group == "not_injury":
            return f"{who} given a rest day"
        if r.s_last == "DNP":
            return f"{who}: veterans often sit out practice and still play" if up else \
                f"{who}: younger players who miss practice often sit"
        return who
    if f == "team":
        return "his team usually plays listed players" if up else "his team often sits listed players"
    if f == "last_week":
        if r.prev_report == "NONE":
            return "not on last week's report"
        last = {"OUT": "Out", "DOUBTFUL": "Doubtful", "QUESTIONABLE": "Questionable",
                "PRACTICE_ONLY": "on the practice report"}.get(r.prev_report, r.prev_report)
        weeks = int(r.streak) + 1
        return f"listed {last} last week" + (f", {weeks} weeks in a row on the report" if weeks >= 3 else "")
    if f == "injury":
        return "listed with " + INJURY_WORDS.get(r.injury_group, "an injury") + (" among others" if r.multi_injury else "")
    if f == "position":
        return f"{POS_WORDS.get(r.pos_group, 'players at his position')} " + ("often play" if up else "often sit") + \
            " with this status"
    bits = []
    if r.postseason:
        bits.append("a playoff game")
    if r.after_bye:
        bits.append("coming off a bye")
    if r.short_week:
        bits.append(f"a short week ({r.weekday} game)")
    if not bits and not pd.isna(r.spread):
        bits.append(f"team favoured by {r.spread:g}" if r.spread > 0 else
                    f"team an underdog by {-r.spread:g}" if r.spread < 0 else "an even game")
    return "the game: " + (", ".join(bits) or "this matchup")


def explain(model, d: pd.DataFrame, ref: dict, name: str, stage: str, max_factors: int = 3) -> list[str]:
    """One short sentence per row (d: the stage's view): the typical play rate for his status, then the biggest
    reasons this player is above or below it. The status-only model just states the rate."""
    key = KEY_COLUMN[stage]
    keys = [str(k) for k in d[key]]
    if name == "status":
        what = "the game status" if stage == "final" else "the practice statuses so far"
        return [_lead(stage, k, ref.get(k, {}).get("play_rate", np.nan)).replace(" play ", " have played ")
                .replace("of the time.", "of the time since 2016.") + f" This option uses {what} alone, nothing about the player."
                for k in keys]
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    p = predict(model, d)
    base = lg(p)
    eff = {}
    for f, cs in FACTORS[stage].items():
        x = d.copy()
        for c in cs:
            x[c] = [ref.get(k, {}).get("values", {}).get(c) for k in keys]
            if c not in CAT:
                x[c] = pd.to_numeric(x[c])
        eff[f] = base - lg(predict(model, x))
    out = []
    for i, r in enumerate(d.itertuples(index=False)):
        if keys[i] not in ref:
            out.append(None)
            continue
        avg = ref[keys[i]]["play_rate"]
        s = _lead(stage, keys[i], avg)
        if abs(p[i] - avg) < 0.03:
            out.append(s + " About average for that.")
            continue
        sign = 1 if p[i] > avg else -1          # explain the direction the shown number actually moved
        reasons = sorted((f for f in FACTORS[stage] if sign * eff[f][i] >= MIN_EFFECT), key=lambda f: -sign * eff[f][i])
        word = "Higher" if sign > 0 else "Lower"
        if reasons:
            s += f" {word} because: " + "; ".join(_phrase(f, r, sign > 0) for f in reasons[:max_factors]) + "."
        else:
            s += f" {word} than average, but no single factor stands out."
        out.append(s)
    return out
