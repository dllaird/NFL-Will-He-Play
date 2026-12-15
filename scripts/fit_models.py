"""Variable selection and model comparison for "will a Questionable / Doubtful player play?".

    python fit_models.py  ->  results/  (metrics, selection paths, importances, calibration, predictions)

Data: data/model_table.csv (model_table.py). Seasons are split by time:
  train      2016-2023: variable selection and every tuning choice, by leave-one-season-out cross-validation
  test       2024-2025: held out; each model is fitted once on all of train and scored here
  2026       weeks played so far: a second, later hold-out, scored by the same fits

Variable selection is done on groups of related inputs (e.g. the three daily practice columns are one group):
  forward    add the group that most lowers cross-validated log loss; stop when the gain is under 0.0005
  lasso      L1 logistic regression; penalty by cross-validation (one-standard-error rule); a group is kept if
             any of its coefficients is non-zero
  boosting   permutation importance of each group in a cross-validated LightGBM model
Because the link between practice and playing has drifted since about 2022, two more checks:
  recency    seasons weighted by age (half-life tuned by forward-chaining CV on train: each of 2020-2023 is
             predicted from the seasons before it only)
  refit      the deployment view: each of 2024, 2025 and 2026 predicted by a model refitted on every earlier
             season
Models: status-only and status + final-practice baselines, logistic regression (all inputs, forward-selected,
lasso), a spline logistic regression, random forest, LightGBM, a neural network, and an average of the best
linear and best tree model. Comparison: log loss (primary), Brier score, AUC, calibration, with game-clustered
bootstrap intervals for each model's log-loss gain over the status + final-practice baseline.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from willheplay.model import CAT, GROUPS as ALL_GROUPS, LGB, ORIGINAL, Dense, Rates, linear  # noqa: E402

from nflscrape import DATA, ROOT  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(7)
TRAIN, TEST, LATER = range(2016, 2024), (2024, 2025), (2026,)

GROUPS = {g: ALL_GROUPS[g] for g in ORIGINAL}     # the 16 groups compared here (fit_stage_models.py adds more)
d = pd.read_csv(DATA / "model_table.csv")
tr, te, la = d[d.season.isin(TRAIN)], d[d.season.isin(TEST)], d[d.season.isin(LATER)]
print(f"train {len(tr):,}  test {len(te):,}  2026 {len(la):,}; played: {tr.played.mean():.3f} / {te.played.mean():.3f}"
      f" / {la.played.mean():.3f}", flush=True)


def weights(df, half_life):
    """Season weights halving every `half_life` seasons back from the newest training season (None = equal)."""
    if not half_life:
        return None
    return 0.5 ** ((df.season.max() - df.season.values) / half_life)


def fit_w(model, df, w=None):
    y = df.played.values
    if w is None:
        return model.fit(df, y)
    if isinstance(model, (LGB, Rates)):
        return model.fit(df, y, sample_weight=w)
    return model.fit(df, y, logisticregression__sample_weight=w)


# ---- evaluation helpers ---------------------------------------------------------------------------------------
def cv_pred(make, df=tr):
    """Leave-one-season-out predictions on the training seasons."""
    p = np.zeros(len(df))
    for s in TRAIN:
        a, b = (df.season != s).values, (df.season == s).values
        p[b] = make().fit(df[a], df.played[a].values).predict_proba(df[b])[:, 1]
    return p


def ll(y, p):
    return log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    cal = LogisticRegression(C=1e6).fit(z.reshape(-1, 1), y)       # calibration slope: 1 is ideal
    bins = pd.qcut(p, 10, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True)
    ece = float((g.size() / len(p) * (g.p.mean() - g.y.mean()).abs()).sum())
    return {"n": int(len(y)), "log_loss": ll(y, p), "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p),
            "cal_slope": float(cal.coef_[0, 0]), "ece": ece}


def boot_gain(y, p, base, clusters, n=2000):
    """Game-clustered bootstrap 95% interval for the log-loss gain over the baseline (positive = better)."""
    lp = -(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))
    lb = -(y * np.log(np.clip(base, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - base, 1e-6, 1)))
    df = pd.DataFrame({"g": clusters, "d": lb - lp}).groupby("g").d.agg(["sum", "count"])
    s, c = df["sum"].values, df["count"].values
    idx = RNG.integers(0, len(s), (n, len(s)))
    gains = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


report = {}
t0 = time.time()

# ---- 1. variable selection -----------------------------------------------------------------------------------
# a) forward selection on cross-validated log loss (status is always in)
y_tr = tr.played.values
chosen, path = ["status"], []
best = ll(y_tr, cv_pred(lambda: linear(chosen, C=1.0)))
path.append({"step": 0, "added": "status", "cv_log_loss": best})
rest = [g for g in GROUPS if g != "status"]
while rest:
    trial = {g: ll(y_tr, cv_pred(lambda g=g: linear(chosen + [g], C=1.0))) for g in rest}
    g = min(trial, key=trial.get)
    gain = best - trial[g]
    path.append({"step": len(path), "added": g, "cv_log_loss": trial[g], "gain": gain,
                 "runner_up": sorted(trial, key=trial.get)[1] if len(trial) > 1 else ""})
    print(f"  forward step {len(path) - 1}: +{g:16s} cv log loss {trial[g]:.4f} (gain {gain:.4f})", flush=True)
    if gain < 0.0005:
        break
    chosen.append(g)
    rest.remove(g)
    best = trial[g]
forward = list(chosen)
pd.DataFrame(path).to_csv(OUT / "selection_forward.csv", index=False)

# b) lasso: penalty by cross-validation, one-standard-error rule
allg = list(GROUPS)
lasso_cv = []
for C in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3, 1.0]:
    p = cv_pred(lambda C=C: linear(allg, C=C, penalty="l1"))
    per = [ll(y_tr[tr.season.values == s], p[tr.season.values == s]) for s in TRAIN]
    lasso_cv.append({"C": C, "cv_log_loss": ll(y_tr, p), "se": float(np.std(per) / np.sqrt(len(per)))})
lc = pd.DataFrame(lasso_cv)
bi = lc.cv_log_loss.idxmin()
C_lasso = float(lc[lc.cv_log_loss <= lc.cv_log_loss[bi] + lc.se[bi]].C.min())
lm = linear(allg, C=C_lasso, penalty="l1").fit(tr, y_tr)
names = lm[0].get_feature_names_out()
coef = pd.Series(lm[-1].coef_[0], index=names)
def source_column(n):
    return n.split("__", 1)[1].replace("missingindicator_", "")


def in_group(n, g):
    b = source_column(n)
    return any(b == c or (c in CAT and b.startswith(c + "_")) or b.startswith(c + "_sp_") for c in GROUPS[g])


lasso_groups = [g for g in GROUPS if any(abs(coef[n]) > 1e-8 for n in names if in_group(n, g))]
lc.to_csv(OUT / "selection_lasso_path.csv", index=False)
coef.round(4).to_csv(OUT / "lasso_coefficients.csv", header=["coef"])
print(f"  lasso: C={C_lasso} keeps {len(lasso_groups)} of {len(GROUPS)} groups: {lasso_groups}", flush=True)


# c) boosting permutation importance (grouped, cross-validated)
def perm_importance(groups, params, reps=3):
    rows = []
    for s in TRAIN:
        a, b = tr[tr.season != s], tr[tr.season == s].copy()
        m = LGB(groups, **params).fit(a, a.played.values)
        base = ll(b.played.values, m.predict_proba(b)[:, 1])
        for g in groups:
            for r in range(reps):
                x = b.copy()
                perm = RNG.permutation(len(x))
                for c in GROUPS[g]:                          # shuffle the group's columns together
                    x[c] = x[c].values[perm]
                rows.append({"group": g, "season": s, "loss_increase": ll(b.played.values, m.predict_proba(x)[:, 1]) - base})
    imp = pd.DataFrame(rows).groupby("group").loss_increase.agg(["mean", "std"])
    return imp.sort_values("mean", ascending=False)


# ---- 2. tuning (all by leave-one-season-out CV on train) ------------------------------------------------------
def tune(name, grid, make):
    res = []
    for params in grid:
        res.append({**params, "cv_log_loss": ll(y_tr, cv_pred(lambda: make(**params)))})
    r = pd.DataFrame(res).sort_values("cv_log_loss")
    r.to_csv(OUT / f"tuning_{name}.csv", index=False)
    bestp = dict(grid[int(r.index[0])])                     # the original values (ints stay ints)
    print(f"  tuned {name}: {bestp}  cv log loss {r.cv_log_loss.iloc[0]:.4f}", flush=True)
    return bestp, float(r.cv_log_loss.iloc[0])


Cs = [{"C": C} for C in (0.01, 0.03, 0.1, 0.3, 1.0)]
p_glm_all, cv_glm_all = tune("glm_all", Cs, lambda C: linear(allg, C=C))
p_glm_fwd, cv_glm_fwd = tune("glm_forward", Cs, lambda C: linear(forward, C=C))
p_spline, cv_spline = tune("spline_forward", Cs, lambda C: linear(forward, C=C, splines=True))
lgb_grid = [{"num_leaves": nl, "min_child_samples": mc, "n_estimators": ne, "learning_rate": 0.02}
            for nl in (7, 15, 31) for mc in (30, 80, 200) for ne in (300, 600, 1000)]
p_lgb, cv_lgb = tune("lightgbm_all", lgb_grid, lambda **k: LGB(allg, **k))
imp = perm_importance(allg, p_lgb)
imp.to_csv(OUT / "selection_boosting_importance.csv")
boost_groups = ["status"] + [g for g in imp.index if g != "status" and imp.loc[g, "mean"] > 0.0005]
print("  boosting importance (log-loss increase when shuffled):",
      {g: round(v, 4) for g, v in imp["mean"].items()}, flush=True)
p_lgb_sel, cv_lgb_sel = tune("lightgbm_selected", lgb_grid, lambda **k: LGB(boost_groups, **k))
rf_grid = [{"min_samples_leaf": m, "max_features": f} for m in (10, 30, 80) for f in (0.2, 0.4)]
p_rf, cv_rf = tune("random_forest", rf_grid, lambda **k: Dense(allg, RandomForestClassifier(
    n_estimators=400, n_jobs=-1, random_state=7, **k), scale=False))
nn_grid = [{"alpha": a, "hidden_layer_sizes": h} for a in (1e-2, 1e-1, 1.0) for h in ((16,), (32, 16))]
p_nn, cv_nn = tune("neural_net", nn_grid, lambda **k: Dense(allg, MLPClassifier(
    max_iter=400, early_stopping=True, random_state=7, **k)))

# ---- 3. fit on all of train, score the held-out seasons ---------------------------------------------------------
MODELS = {
    "Status only": lambda: Rates(["status"]),
    "Status + final practice": lambda: Rates(["status", "final_practice"]),
    "Logistic, all inputs": lambda: linear(allg, **p_glm_all),
    "Logistic, forward-selected": lambda: linear(forward, **p_glm_fwd),
    "Logistic, lasso": lambda: linear(allg, C=C_lasso, penalty="l1"),
    "Spline logistic, forward-selected": lambda: linear(forward, splines=True, **p_spline),
    "Random forest": lambda: Dense(allg, RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=7, **p_rf),
                                   scale=False),
    "LightGBM, all inputs": lambda: LGB(allg, **p_lgb),
    "LightGBM, selected": lambda: LGB(boost_groups, **p_lgb_sel),
    "Neural network": lambda: Dense(allg, MLPClassifier(max_iter=400, early_stopping=True, random_state=7, **p_nn)),
}
cv_scores = {"Logistic, all inputs": cv_glm_all, "Logistic, forward-selected": cv_glm_fwd,
             "Spline logistic, forward-selected": cv_spline, "LightGBM, all inputs": cv_lgb,
             "LightGBM, selected": cv_lgb_sel, "Random forest": cv_rf, "Neural network": cv_nn}
pred = {}
for name, make in MODELS.items():
    m = make().fit(tr, y_tr)
    pred[name] = {"test": m.predict_proba(te)[:, 1], "2026": m.predict_proba(la)[:, 1]}
lin_best = min(["Logistic, all inputs", "Logistic, forward-selected", "Logistic, lasso",
                "Spline logistic, forward-selected"], key=lambda k: cv_scores.get(k, 9))
tree_best = min(["LightGBM, all inputs", "LightGBM, selected", "Random forest"], key=lambda k: cv_scores.get(k, 9))
pred["Average of best linear + best tree"] = {k: (pred[lin_best][k] + pred[tree_best][k]) / 2 for k in ("test", "2026")}

rows = []
for name, pr in pred.items():
    for split, df in (("test", te), ("2026", la)):
        y, p, base = df.played.values, pr[split], pred["Status + final practice"][split]
        isq = (df.status == "Questionable").values
        lo, hi = boot_gain(y, p, base, df.game_id.values)
        rows.append({"model": name, "split": split, **metrics(y, p), "q_log_loss": ll(y[isq], p[isq]),
                     "q_auc": roc_auc_score(y[isq], p[isq]), "gain_vs_baseline": ll(y, base) - ll(y, p),
                     "gain_lo": lo, "gain_hi": hi, "cv_log_loss": cv_scores.get(name)})
res = pd.DataFrame(rows)
res.to_csv(OUT / "metrics.csv", index=False)

# does the daily practice detail help? the forward-selected logistic with and without it, and on full weeks only
abl = []
nodaily = lambda gs: [g for g in gs if g not in ("daily_practice", "practice_trend")]
for label, make in (("logistic, forward-selected", lambda: linear(forward, **p_glm_fwd)),
                    ("logistic, without daily practice", lambda: linear(nodaily(forward), **p_glm_fwd)),
                    ("LightGBM, all inputs", lambda: LGB(allg, **p_lgb)),
                    ("LightGBM, without daily practice", lambda: LGB(nodaily(allg), **p_lgb))):
    m = make().fit(tr, y_tr)
    for split, df in (("test", te), ("2026", la)):
        p = m.predict_proba(df)[:, 1]
        fw = df.full_week.values == 1
        abl.append({"spec": label, "split": split, "log_loss": ll(df.played.values, p),
                    "log_loss_full_weeks": ll(df.played.values[fw], p[fw]), "n_full_weeks": int(fw.sum())})
abl = pd.DataFrame(abl)
abl.to_csv(OUT / "daily_practice_ablation.csv", index=False)

# calibration table for the best model on test
best_name = res[res.split == "test"].sort_values("log_loss").model.iloc[0]
p = pred[best_name]["test"]
cal = pd.DataFrame({"p": p, "y": te.played.values}).groupby(pd.cut(p, [0, .1, .3, .5, .6, .7, .8, .9, 1]),
                                                             observed=True).agg(n=("y", "size"), mean_p=("p", "mean"),
                                                                                played=("y", "mean"))
cal.to_csv(OUT / "calibration_best.csv")
pd.DataFrame({"season": te.season, "week": te.week, "team": te.team, "player": te.player, "status": te.status,
              "played": te.played, **{k: v["test"] for k, v in pred.items()}}).to_csv(OUT / "test_predictions.csv",
                                                                                      index=False)
glm = linear(forward, **p_glm_fwd).fit(tr, y_tr)
pd.Series(glm[-1].coef_[0], index=glm[0].get_feature_names_out()).round(4).to_csv(
    OUT / "forward_glm_coefficients.csv", header=["coef"])

# recency weighting: half-life by forward-chaining CV on the training seasons
FWD_TEST = range(2020, 2024)
SHORT = {"Status + final practice": lambda: Rates(["status", "final_practice"]),
         "Spline logistic, forward-selected": lambda: linear(forward, splines=True, **p_spline),
         "LightGBM, all inputs": lambda: LGB(allg, **p_lgb)}
rec = []
for name, make in SHORT.items():
    for hl in (None, 6, 3, 1.5):
        ys, ps = [], []
        for s in FWD_TEST:
            a, b = tr[tr.season < s], tr[tr.season == s]
            m = fit_w(make(), a, weights(a, hl))
            ys.append(b.played.values); ps.append(m.predict_proba(b)[:, 1])
        rec.append({"model": name, "half_life": hl or "none", "fwd_cv_log_loss": ll(np.concatenate(ys), np.concatenate(ps))})
rec = pd.DataFrame(rec)
rec.to_csv(OUT / "recency_tuning.csv", index=False)
best_hl = {n: g.sort_values("fwd_cv_log_loss").half_life.iloc[0] for n, g in rec.groupby("model")}
best_hl = {n: (None if v == "none" else float(v)) for n, v in best_hl.items()}
print("\n", rec.round(4).to_string(index=False), "\n chosen half-lives:", best_hl, flush=True)

# refit every season: 2024, 2025, 2026 each from all earlier seasons, equal weights and recency-weighted
ref_rows, ref_pred = [], {}
for name, make in SHORT.items():
    for wlabel, hl in (("equal weights", None), ("recency-weighted", best_hl[name])):
        if wlabel == "recency-weighted" and hl is None:
            continue
        ys, ps, gs = [], [], []
        for s in (2024, 2025, 2026):
            a, b = d[(d.season >= 2016) & (d.season < s)], d[d.season == s]
            m = fit_w(make(), a, weights(a, hl))
            ys.append(b.played.values); ps.append(m.predict_proba(b)[:, 1]); gs.append(b.game_id.values)
        y, p, g = np.concatenate(ys), np.concatenate(ps), np.concatenate(gs)
        ref_pred[(name, wlabel)] = (y, p, g)
for (name, wlabel), (y, p, g) in ref_pred.items():
    by, bp, _ = ref_pred[("Status + final practice", "equal weights")]
    lo, hi = boot_gain(y, p, bp, g)
    ref_rows.append({"model": name, "weights": wlabel, **metrics(y, p), "gain_vs_baseline": ll(y, bp) - ll(y, p),
                     "gain_lo": lo, "gain_hi": hi})
ref = pd.DataFrame(ref_rows)
ref.to_csv(OUT / "refit_each_season.csv", index=False)
print("\n refit each season (2024-2026 pooled):\n", ref.round(4).to_string(index=False), flush=True)

report.update(forward=forward, lasso_C=C_lasso, lasso_groups=lasso_groups, boost_groups=boost_groups,
              tuned={"glm_all": p_glm_all, "glm_forward": p_glm_fwd, "spline": p_spline, "lightgbm": p_lgb,
                     "lightgbm_selected": p_lgb_sel, "random_forest": p_rf, "neural_net": p_nn},
              best_on_test=best_name, half_lives=best_hl, seconds=round(time.time() - t0))
json.dump(report, open(OUT / "summary.json", "w"), indent=1, default=str)
pd.set_option("display.width", 220)
print("\n", res.round(4).to_string(index=False))
print("\n", abl.round(4).to_string(index=False))
print("\n", cal.round(3).to_string())
print(json.dumps(report, default=str))
