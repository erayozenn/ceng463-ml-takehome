"""Question 5 - robustness, statistical comparison, model selection and the single test evaluation.

Run from the project root, in this order:
    python src/q5.py cv       # (a) 5-fold StratifiedGroupKFold on TRAIN: mean/sd per candidate + out-of-fold predictions
    python src/q5.py fit      # refit every candidate on TRAIN (one thread, timed) and cache the fitted models
    python src/q5.py robust   # (b) multiplicative measurement noise on VALIDATION inputs, 5 severities
    python src/q5.py boot     # (c) paired cluster bootstrap of Macro-F1 differences (OOF; VALIDATION as secondary)
    python src/q5.py mcda     # (d) multi-criteria table, weights, sensitivity analysis
    python src/q5.py freeze   # (e) write results/frozen_config.json  -> COMMIT IT before the next step
    python src/q5.py test     # (e) one evaluation of all frozen candidates on TEST (UNSW-NB15 and the Q3 NVD 2025 split)
    python src/q5.py checks   # numbers used only in the report text (after `test`; diagnostics, changes nothing)
    python src/q5.py          # cv, fit, robust, boot, mcda, freeze (never `test`)
Set Q5_SMOKE=1 for a quick run on small data (outputs in results/smoke_q5/; `test` is refused in smoke mode).

Protocol. Candidates and their hyper-parameters are frozen from Q2/Q4 (results/q2_best.json, results/q4_best.json);
nothing is re-tuned here. Refit set = TRAIN only, so the models in (b), (d) and (e) are exactly the ones tested.
TEST is read only by `test`, which refuses to run unless results/frozen_config.json is committed and unchanged.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             mean_absolute_error, precision_recall_fscore_support, r2_score,
                             root_mean_squared_error)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

import q2  # noqa: E402
import q4  # noqa: E402
import report_utils as ru  # noqa: E402
from config import CLASS_ORDER, ROOT, SEED, SPLITS, UNSW_TARGET  # noqa: E402
from data import load_unsw_splits  # noqa: E402
from report_utils import PALETTE, TEXT2, plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, message=".*infrequent.*")
T = UNSW_TARGET
K = len(CLASS_ORDER)
SMOKE = os.environ.get("Q5_SMOKE") == "1"
RES = ROOT / "results"
if SMOKE:
    RES = ROOT / "results" / "smoke_q5"
    RES.mkdir(parents=True, exist_ok=True)
    ru.TABLES = ru.FIGURES = RES
CACHE = ROOT / "data" / ("q5_models_smoke.joblib" if SMOKE else "q5_models.joblib")
SUMMARY = RES / "q5_summary.json"
FROZEN = ROOT / "results" / "frozen_config.json"

# ---- decisions (docs/plan.md v3 + choices made on 2026-12-04) ----
CANDIDATES = ["LR", "kNN", "DecisionTree", "RandomForest", "GradientBoosting"]   # >= 1 linear, >= 1 ensemble
FAMILY = {"LR": "linear", "kNN": "instance-based", "DecisionTree": "single tree",
          "RandomForest": "ensemble (bagging)", "GradientBoosting": "ensemble (boosting)"}
CV_FOLDS = 5
EPS = [0.0, 0.1, 0.25, 0.5, 1.0]          # severities of x' = x * exp(eps * z)
B = 2000                                   # bootstrap resamples
WEIGHTS = {"performance": 0.35, "robustness": 0.25, "cost": 0.15, "interpretability": 0.15, "complexity": 0.10}
# Ordinal rubrics, defined before scoring. Interpretability: how much of the decision a security analyst can read.
INTERP_RUBRIC = {5: "whole model readable by a person (short rule list or a few coefficients)",
                 4: "global structure inspectable: one tree whose paths can be read, or one coefficient per feature and class",
                 3: "no global model, but each prediction has a natural explanation (the nearest training flows)",
                 2: "many trees; only post-hoc explanations (feature importance)",
                 1: "no native explanation"}
COMPLEX_RUBRIC = {5: "no feature scaling, one small model object, few coupled settings",
                  4: "needs scaling or a large model object, but trains in one simple step",
                  3: "needs the whole training set at prediction time, or sequential training with coupled settings",
                  2: "several coupled stages or custom code to deploy",
                  1: "research prototype"}
INTERP = {"LR": 4, "kNN": 3, "DecisionTree": 4, "RandomForest": 2, "GradientBoosting": 2}
INTERP_WHY = {"LR": "10 x 67 coefficients on standardised inputs", "kNN": "neighbours can be shown, no global model",
              "DecisionTree": "depth 12, about 600 leaves; every decision is one readable path",
              "RandomForest": "50 unpruned trees", "GradientBoosting": "202 rounds x 10 trees"}
COMPLEX = {"LR": 4, "kNN": 3, "DecisionTree": 5, "RandomForest": 4, "GradientBoosting": 3}
COMPLEX_WHY = {"LR": "log1p + scaling pipeline, small model", "kNN": "scaling + stores all 32k TRAIN flows",
               "DecisionTree": "no scaling, small tree", "RandomForest": "no scaling, large forest object",
               "GradientBoosting": "sequential 2,020 trees, 3 coupled settings"}
TIE_BREAK = "higher mean CV Macro-F1, then fewer training seconds"

if SMOKE:
    EPS, B = [0.0, 0.25, 1.0], 200


# ------------------------------------------------------------------------------------------------- helpers
def load_summary():
    return json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}


def save_summary(upd):
    s = load_summary()
    s.update(upd)
    SUMMARY.write_text(json.dumps(s, indent=2, default=float), encoding="utf-8")


def mf1(y, p):
    return f1_score(y, p, average="macro", labels=CLASS_ORDER, zero_division=0)


def params():
    """Frozen hyper-parameters from Q2/Q4 (not re-tuned)."""
    b2 = json.loads((ROOT / "results" / "q2_best.json").read_text())
    b4 = json.loads((ROOT / "results" / "q4_best.json").read_text())
    p = {"LR": b2["LR"], "kNN": b2["kNN"], "DecisionTree": b4["DecisionTree"],
         "RandomForest": b4["RandomForest"], "GradientBoosting": b4["GradientBoosting"]}
    if SMOKE:
        p["GradientBoosting"] = {**p["GradientBoosting"], "n_estimators": 15}
    return p


def make(name, p, d, n_jobs=1):
    if name == "LR":
        return q2.make("LR", p, d["cat"], d["num"])
    return q4.make(name, p, d["cat"], d["num"], n_jobs=n_jobs)


def splits():
    d = load_unsw_splits()
    if SMOKE:
        d = dict(d)
        d["train"] = d["train"].sample(5000, random_state=SEED).reset_index(drop=True)
        d["val"] = d["val"].sample(2000, random_state=SEED).reset_index(drop=True)
    return d


def codes(y):
    return pd.Categorical(y, categories=CLASS_ORDER).codes.astype(np.int64)


def macro_f1_weighted(yc, pc, w):
    """Macro-F1 over all K classes from integer codes with row weights (bootstrap counts). Classes without
    support and predictions get F1 = 0, as in sklearn with labels=all classes and zero_division=0."""
    cm = np.bincount(yc * K + pc, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    f1 = np.divide(2 * tp, den, out=np.zeros(K), where=den > 0)
    return f1.mean()


# ------------------------------------------------------------------------------------------------- (a) CV
def _fold(name, p, d, tr_idx, te_idx, k):
    with threadpool_limits(limits=1):
        X, y = d["train"][d["feats"]], d["train"][T]
        est = make(name, p, d).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        pred = est.predict(X.iloc[te_idx])
        ptr = est.predict(X.iloc[tr_idx])
    return name, k, te_idx, pred, mf1(y.iloc[te_idx], pred), accuracy_score(y.iloc[te_idx], pred), mf1(y.iloc[tr_idx], ptr)


def cv():
    d, P = splits(), params()
    tr = d["train"]
    sgkf = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(tr, tr[T], tr["grp"]))
    for a, b in folds:
        assert not set(tr["grp"].iloc[a]) & set(tr["grp"].iloc[b])
    jobs = [(n, k) for n in sorted(CANDIDATES, key=lambda n: n != "GradientBoosting") for k in range(CV_FOLDS)]
    slim = {"train": tr[d["feats"] + [T]], "feats": d["feats"], "cat": d["cat"], "num": d["num"]}  # small payload
    t0 = time.perf_counter()
    out = Parallel(n_jobs=min(10, len(jobs)), verbose=5)(
        delayed(_fold)(n, P[n], slim, folds[k][0], folds[k][1], k) for n, k in jobs)
    oof = pd.DataFrame({"id": tr["id"], "grp": tr["grp"], "y": tr[T]})
    fold_of = np.empty(len(tr), dtype=int)
    rows = []
    for name, k, te_idx, pred, f1, acc, f1tr in out:
        oof.loc[te_idx, name] = pred
        fold_of[te_idx] = k
        rows.append({"model": name, "fold": k + 1, "macro_f1": f1, "accuracy": acc, "train_macro_f1": f1tr,
                     "n_test": len(te_idx), "worms_in_fold": int((tr[T].iloc[te_idx] == "Worms").sum())})
    oof["fold"] = fold_of + 1
    oof.to_csv(RES / "q5_oof.csv", index=False)
    per_fold = pd.DataFrame(rows).sort_values(["model", "fold"])
    per_fold.to_csv(ru.TABLES / "q5_cv_folds.csv", index=False)
    agg = per_fold.groupby("model").agg(cv_macro_f1_mean=("macro_f1", "mean"), cv_macro_f1_sd=("macro_f1", "std"),
                                        cv_accuracy_mean=("accuracy", "mean"), cv_accuracy_sd=("accuracy", "std"),
                                        train_macro_f1_mean=("train_macro_f1", "mean")).reindex(CANDIDATES)
    agg["oof_macro_f1"] = [mf1(oof["y"], oof[n]) for n in CANDIDATES]
    # Worms has ~35 TRAIN flows (~7 per fold): report Macro-F1 over the nine other classes as well
    nine = [c for c in CLASS_ORDER if c != "Worms"]
    agg["cv_macro_f1_without_worms"] = [
        np.mean([f1_score(oof.loc[oof.fold == f, "y"], oof.loc[oof.fold == f, n], labels=nine, average="macro",
                          zero_division=0) for f in range(1, CV_FOLDS + 1)]) for n in CANDIDATES]
    agg.insert(0, "family", [FAMILY[n] for n in CANDIDATES])
    ru.save_table(agg, "q5_cv", "Five-fold StratifiedGroupKFold on TRAIN (seed 463): mean and sample sd over folds; "
                  "OOF = Macro-F1 of the pooled out-of-fold predictions.")
    wide = per_fold.pivot(index="fold", columns="model", values="macro_f1")[CANDIDATES]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, n in enumerate(CANDIDATES):
        ax.plot(np.full(CV_FOLDS, i) + np.linspace(-0.12, 0.12, CV_FOLDS), wide[n], "o", color=PALETTE[0], ms=4)
        ax.errorbar(i, agg.loc[n, "cv_macro_f1_mean"], yerr=agg.loc[n, "cv_macro_f1_sd"], fmt="s",
                    color=PALETTE[1], capsize=4, ms=6)
    ax.set_xticks(range(len(CANDIDATES)), CANDIDATES)
    ax.set(ylabel="Macro-F1", title="Per-fold Macro-F1 (dots) and mean ± sd (squares), 5-fold group CV on TRAIN")
    ru.save_fig(fig, "q5_cv")
    save_summary({"q5_cv": agg.drop(columns="family").round(4).to_dict(orient="index"),
                  "q5_cv_fold_sizes": per_fold.groupby("fold").n_test.first().to_dict(),
                  "q5_cv_worms_per_fold": per_fold.groupby("fold").worms_in_fold.first().to_dict(),
                  "q5_cv_runtime_s": time.perf_counter() - t0, "q5_params": P})
    print(agg.round(4).to_string())


# ------------------------------------------------------------------------------------- fit + timing (cost)
def fit():
    d, P = splits(), params()
    Xtr, ytr, Xva, yva = d["train"][d["feats"]], d["train"][T], d["val"][d["feats"]], d["val"][T]
    warm = Xtr.sample(min(2000, len(Xtr)), random_state=SEED).index
    fitted, rows = {}, []
    with threadpool_limits(limits=1):
        for n in CANDIDATES:
            make(n, P[n], d).fit(Xtr.loc[warm], ytr.loc[warm])
            est = make(n, P[n], d)
            t0 = time.perf_counter()
            est.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            est.predict(Xva)
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                pred = est.predict(Xva)
                times.append(time.perf_counter() - t0)
            fitted[n] = est
            rows.append({"model": n, "fit_s": fit_s, "predict_ms_per_1k": 1e6 * float(np.median(times)) / len(Xva),
                         "val_macro_f1": mf1(yva, pred), "val_accuracy": accuracy_score(yva, pred),
                         "model_size_mb": len(__import__("pickle").dumps(est)) / 1e6})
            print(f"  {n:16s} fit {fit_s:7.1f}s  VAL Macro-F1 {rows[-1]['val_macro_f1']:.4f}", flush=True)
    joblib.dump(fitted, CACHE)
    tab = pd.DataFrame(rows).set_index("model")
    ru.save_table(tab, "q5_cost", "Candidates refitted on TRAIN with one thread (warm-up on 2,000 rows first); "
                  "inference = median of 3 predictions of VALIDATION; size = pickled pipeline.")
    save_summary({"q5_cost": tab.round(4).to_dict(orient="index")})
    print(tab.round(4).to_string())


def fitted_models(d):
    if not CACHE.exists():
        sys.exit("run `python src/q5.py fit` first")
    return joblib.load(CACHE)


# --------------------------------------------------------------------------------------------- (b) robustness
HEADER_FIELDS = ["sttl", "stcpb", "dtcpb"]   # TTL and TCP initial sequence numbers: header values, not measurements


def noise_columns(d, exclude_headers=True):
    """Numeric columns that get noise: more than 5 distinct TRAIN values (flags and small codes are excluded) and,
    in the main scenario, not a protocol header field (decision 2026-12-04: relative measurement noise is realistic
    for sizes, times, rates and counts, not for an exact TTL value that cannot exceed 255)."""
    tr = d["train"]
    cols = [c for c in d["num"] if tr[c].nunique() > 5 and not (exclude_headers and c in HEADER_FIELDS)]
    ints = [c for c in cols if np.allclose(tr[c], np.round(tr[c]))]
    return cols, ints


def corrupt(X, cols, ints, eps, z):
    """x' = x * exp(eps * z): relative measurement noise; zeros stay zero, signs never flip; integer columns rounded."""
    Xn = X.copy()
    if eps == 0:
        return Xn
    vals = X[cols].to_numpy(dtype=float) * np.exp(eps * z)
    Xn[cols] = vals
    Xn[ints] = np.round(Xn[ints])
    return Xn


def robust():
    d = splits()
    fitted = fitted_models(d)
    Xva, yva = d["val"][d["feats"]], d["val"][T]
    cols, ints = noise_columns(d)
    z = np.random.default_rng(SEED).standard_normal((len(Xva), len(cols)))   # drawn once, shared by all models/eps
    rows = []
    for eps in EPS:
        Xn = corrupt(Xva, cols, ints, eps, z)
        changed = (np.abs(Xn[cols].to_numpy() - Xva[cols].to_numpy()) > 1e-12).mean()
        rel = np.abs(np.exp(eps * z) - 1)
        for n in CANDIDATES:
            pred = fitted[n].predict(Xn)
            rows.append({"eps": eps, "model": n, "macro_f1": mf1(yva, pred), "accuracy": accuracy_score(yva, pred),
                         "share_cells_changed": changed, "median_relative_change": float(np.median(rel))})
        print(f"  eps={eps}: " + ", ".join(f"{r['model']} {r['macro_f1']:.3f}" for r in rows[-len(CANDIDATES):]),
              flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(ru.TABLES / "q5_robustness_long.csv", index=False)
    wide = tab.pivot(index="eps", columns="model", values="macro_f1")[CANDIDATES]
    base = wide.loc[0.0]
    retained = (wide.loc[[e for e in EPS if e > 0]] / base).mean()
    out = wide.T.copy()
    out.columns = [f"eps={e:g}" for e in wide.index]
    out["retained (mean over eps>0)"] = retained
    out["drop at max eps"] = base - wide.loc[max(EPS)]
    ru.save_table(out, "q5_robustness", "VALIDATION Macro-F1 under multiplicative noise x*exp(eps*z) on "
                  f"{len(cols)} numeric columns (same z for all models); retained = mean F1(eps)/F1(0) over eps>0.")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    marks = ["o", "s", "^", "D", "v"]
    colors = PALETTE + ["#8e44ad"]
    for i, n in enumerate(CANDIDATES):
        ax.plot(wide.index, wide[n], marker=marks[i], color=colors[i % len(colors)], label=n)
    ax.set(xlabel="noise severity eps  (x' = x·exp(eps·z))", ylabel="Macro-F1 (VALIDATION)",
           title="Robustness to relative measurement noise")
    ax.legend(fontsize=7)
    ru.save_fig(fig, "q5_robustness")
    med = tab.groupby("eps").median_relative_change.first()
    # control variant: header fields noised as well (the first version of the scenario)
    c2, i2 = noise_columns(d, exclude_headers=False)
    z2 = np.random.default_rng(SEED).standard_normal((len(Xva), len(c2)))
    ctrl = pd.DataFrame({n: [mf1(yva, fitted[n].predict(corrupt(Xva, c2, i2, e, z2))) for e in EPS]
                         for n in CANDIDATES}, index=pd.Index(EPS, name="eps")).T
    ctrl.columns = [f"eps={e:g}" for e in EPS]
    ru.save_table(ctrl, "q5_robustness_control", "Control variant: VALIDATION Macro-F1 when the header fields "
                  f"{HEADER_FIELDS} are noised as well ({len(c2)} columns).")
    save_summary({"q5_robustness_control": ctrl.round(4).to_dict(orient="index"),"q5_robustness": out.round(4).to_dict(orient="index"), "q5_noise_columns": cols,
                  "q5_noise_integer_columns": ints, "q5_noise_excluded": [c for c in d["num"] if c not in cols],
                  "q5_noise_median_relative_change": med.round(4).to_dict()})
    print(out.round(4).to_string())


# ---------------------------------------------------------------------------------------------- (c) bootstrap
def cluster_bootstrap(y, preds, groups, b, seed):
    """Paired cluster bootstrap: resample feature-vector groups with replacement; every model is scored on the
    same resample. Returns an array (b, n_models) of Macro-F1 values."""
    yc = codes(y)
    pcs = [codes(p) for p in preds]
    g = pd.factorize(groups)[0]
    G = g.max() + 1
    rng = np.random.default_rng(seed)
    out = np.empty((b, len(preds)))
    for i in range(b):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[g].astype(float)
        out[i] = [macro_f1_weighted(yc, pc, w) for pc in pcs]
    return out


def boot():
    s = load_summary()
    oof = pd.read_csv(RES / "q5_oof.csv")
    cvm = pd.Series({n: v["cv_macro_f1_mean"] for n, v in s["q5_cv"].items()}).reindex(CANDIDATES)
    order = cvm.sort_values(ascending=False).index.tolist()
    best = order[0]
    # sanity: weighted macro-F1 with unit weights equals sklearn
    assert abs(macro_f1_weighted(codes(oof.y), codes(oof[best]), np.ones(len(oof))) - mf1(oof.y, oof[best])) < 1e-12
    res = {}
    for src in ("OOF (TRAIN, 5-fold)", "VALIDATION (fit on TRAIN)"):
        if src.startswith("OOF"):
            y, groups, preds = oof.y, oof.grp, [oof[n] for n in CANDIDATES]
        else:
            d = splits()
            fitted = fitted_models(d)
            y, groups = d["val"][T], d["val"]["grp"]
            preds = [fitted[n].predict(d["val"][d["feats"]]) for n in CANDIDATES]
        bs = cluster_bootstrap(y, preds, groups, B, SEED)
        obs = np.array([mf1(y, p) for p in preds])
        bi = CANDIDATES.index(best)
        for j, n in enumerate(CANDIDATES):
            if n == best:
                continue
            diff = bs[:, bi] - bs[:, j]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            res[(src, f"{best} - {n}")] = {"observed diff": obs[bi] - obs[j], "CI low": lo, "CI high": hi,
                                           "share > 0": float((diff > 0).mean()), "n units (groups)": int(groups.nunique()),
                                           "n rows": len(y)}
        if src.startswith("OOF"):
            boot_oof = bs
    tab = pd.DataFrame(res).T
    tab.index.names = ["predictions", "difference"]
    ru.save_table(tab, "q5_bootstrap", f"Paired cluster bootstrap of Macro-F1 differences ({B} resamples, unit = "
                  "feature-vector group, 95% percentile intervals). The reference model is the best by mean CV Macro-F1.")
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bi = CANDIDATES.index(best)
    for j, n in enumerate([c for c in CANDIDATES if c != best]):
        diff = boot_oof[:, bi] - boot_oof[:, CANDIDATES.index(n)]
        ax.hist(diff, bins=50, alpha=0.55, color=(PALETTE + ["#8e44ad"])[j], label=f"{best} - {n}")
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set(xlabel="Macro-F1 difference (OOF bootstrap)", ylabel="resamples", title="Bootstrap distributions")
    ax.legend(fontsize=7)
    ru.save_fig(fig, "q5_bootstrap")
    save_summary({"q5_bootstrap_reference": best, "q5_bootstrap_B": B,
                  "q5_bootstrap": {f"{a} | {b}": v for (a, b), v in tab.round(4).to_dict(orient="index").items()}})
    print(tab.round(4).to_string())


# ------------------------------------------------------------------------------------------------- (d) MCDA
def normalise(raw, higher_better, how="minmax"):
    x = raw if higher_better else -raw
    if how == "minmax":
        return (x - x.min()) / (x.max() - x.min())
    return (x.rank(method="average") - 1) / (len(x) - 1)     # "rank"


def mcda_scores(raw, weights, how="minmax"):
    sc = pd.DataFrame({
        "performance": normalise(raw["performance"], True, how),
        "robustness": normalise(raw["robustness"], True, how),
        "cost": normalise(raw["cost"], False, how),
        "interpretability": (raw["interpretability"] - 1) / 4,
        "complexity": (raw["complexity"] - 1) / 4})
    w = pd.Series(weights) / sum(weights.values())
    return sc, (sc[w.index] * w).sum(axis=1)


def winner(total, raw):
    top = total[total >= total.max() - 1e-12].index
    if len(top) == 1:
        return top[0]
    return raw.loc[top].sort_values(["performance", "cost"], ascending=[False, True]).index[0]   # TIE_BREAK


def mcda():
    s = load_summary()
    cvm = pd.Series({n: s["q5_cv"][n]["cv_macro_f1_mean"] for n in CANDIDATES})
    rob = pd.Series({n: s["q5_robustness"][n]["retained (mean over eps>0)"] for n in CANDIDATES})
    cost = pd.DataFrame(s["q5_cost"]).T.reindex(CANDIDATES)
    # cost: mean of the min-max-normalised log10 training seconds and log10 inference ms per 1k flows
    lf, lp = np.log10(cost["fit_s"].astype(float)), np.log10(cost["predict_ms_per_1k"].astype(float))
    cost_index = ((lf - lf.min()) / (lf.max() - lf.min()) + (lp - lp.min()) / (lp.max() - lp.min())) / 2
    raw = pd.DataFrame({"performance": cvm, "robustness": rob, "cost": cost_index,
                        "interpretability": pd.Series(INTERP), "complexity": pd.Series(COMPLEX)}).reindex(CANDIDATES)
    sc, total = mcda_scores(raw, WEIGHTS)
    chosen = winner(total, raw)
    table = pd.concat({"raw": raw.assign(fit_s=cost["fit_s"].astype(float),
                                         predict_ms_per_1k=cost["predict_ms_per_1k"].astype(float)),
                       "normalised": sc.assign(weighted_total=total)}, axis=1)
    ru.save_table(table, "q5_mcda", "Multi-criteria table. Raw: CV Macro-F1, retained share of Macro-F1 under noise, "
                  "cost index (0 = cheapest), rubric scores 1-5. Normalised to [0,1] (min-max; rubrics (s-1)/4), "
                  f"weights {WEIGHTS}.")
    rub = pd.DataFrame({"interpretability": pd.Series(INTERP), "why (interpretability)": pd.Series(INTERP_WHY),
                        "complexity": pd.Series(COMPLEX), "why (complexity)": pd.Series(COMPLEX_WHY)}).reindex(CANDIDATES)
    rub.to_csv(ru.TABLES / "q5_rubric_scores.csv")

    # sensitivity (1): one weight at a time x0.8 / x1.2 and set to 0 (others renormalised)
    sens = []
    for c in WEIGHTS:
        for f in (0.0, 0.8, 1.2):
            w = dict(WEIGHTS)
            w[c] = WEIGHTS[c] * f
            _, tot = mcda_scores(raw, w)
            sens.append({"change": f"{c} x{f:g}" if f else f"without {c}", "winner": winner(tot, raw),
                         "margin to 2nd": float(np.sort(tot)[-1] - np.sort(tot)[-2])})
    for how in ("rank",):
        _, tot = mcda_scores(raw, WEIGHTS, how)
        sens.append({"change": "rank normalisation instead of min-max", "winner": winner(tot, raw),
                     "margin to 2nd": float(np.sort(tot)[-1] - np.sort(tot)[-2])})
    # Worms has ~7 TRAIN flows per fold: does the choice rest on that class? (performance = CV Macro-F1 over 9 classes)
    raw9 = raw.assign(performance=pd.Series({n: s["q5_cv"][n]["cv_macro_f1_without_worms"] for n in CANDIDATES}))
    _, tot = mcda_scores(raw9, WEIGHTS)
    sens.append({"change": "performance = CV Macro-F1 without Worms", "winner": winner(tot, raw9),
                 "margin to 2nd": float(np.sort(tot)[-1] - np.sort(tot)[-2])})
    for name, w in (("equal weights", {k: 0.2 for k in WEIGHTS}),
                    ("performance-heavy (0.5/0.2/0.1/0.1/0.1)", {"performance": 0.5, "robustness": 0.2, "cost": 0.1,
                                                                  "interpretability": 0.1, "complexity": 0.1})):
        _, tot = mcda_scores(raw, w)
        sens.append({"change": name, "winner": winner(tot, raw), "margin to 2nd": float(np.sort(tot)[-1] - np.sort(tot)[-2])})
    sens = pd.DataFrame(sens).set_index("change")
    ru.save_table(sens, "q5_sensitivity", "Sensitivity of the selected model to the weights.")
    # sensitivity (2): one weight swept from 0 to 0.7, the others keep their relative sizes
    sweep = []
    for c in WEIGHTS:
        rest = {k: v for k, v in WEIGHTS.items() if k != c}
        for wc in np.linspace(0, 0.7, 15):
            w = {k: v / sum(rest.values()) * (1 - wc) for k, v in rest.items()} | {c: wc}
            _, tot = mcda_scores(raw, w)
            sweep.append({"criterion": c, "weight": wc, "winner": winner(tot, raw)})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(ru.TABLES / "q5_weight_sweep.csv", index=False)
    # sensitivity (3): 10,000 random weight vectors, uniform on the simplex
    rng = np.random.default_rng(SEED)
    Wr = rng.dirichlet(np.ones(len(WEIGHTS)), 10_000 if not SMOKE else 500)
    wins = pd.Series([winner(mcda_scores(raw, dict(zip(WEIGHTS, w)))[1], raw) for w in Wr]).value_counts(normalize=True)
    wins = wins.reindex(CANDIDATES).fillna(0)
    ru.save_table(wins.to_frame("share of random weight vectors won"), "q5_random_weights",
                  "Share of 10,000 random weight vectors (uniform on the simplex) for which each model wins.")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    cmap = {n: (PALETTE + ["#8e44ad"])[i] for i, n in enumerate(CANDIDATES)}
    for i, c in enumerate(WEIGHTS):
        sub = sweep[sweep.criterion == c]
        ax[0].scatter(sub.weight, np.full(len(sub), i), c=[cmap[w] for w in sub.winner], s=40, marker="s")
        ax[0].plot([WEIGHTS[c]], [i], marker="|", color="black", ms=16)
    ax[0].set_yticks(range(len(WEIGHTS)), list(WEIGHTS))
    ax[0].set(xlabel="weight of this criterion (others rescaled; | = chosen weight)", title="Winner when one weight varies")
    for n in CANDIDATES:
        ax[0].scatter([], [], c=cmap[n], marker="s", label=n)
    ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)
    ax[0].grid(False)
    ax[1].barh(CANDIDATES, wins.values, color=[cmap[n] for n in CANDIDATES])
    ax[1].set(xlabel="share of random weight vectors won", title="10,000 random weights")
    fig.tight_layout()
    ru.save_fig(fig, "q5_sensitivity")
    save_summary({"q5_mcda_raw": raw.round(4).to_dict(orient="index"), "q5_mcda_total": total.round(4).to_dict(),
                  "q5_selected": chosen, "q5_weights": WEIGHTS, "q5_random_weight_wins": wins.round(4).to_dict(),
                  "q5_sensitivity_winners": sens["winner"].value_counts().to_dict()})
    print(table.round(3).to_string(), sens, wins, f"SELECTED: {chosen}", sep="\n\n")


# ------------------------------------------------------------------------------------------- (e) freeze, test
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if SMOKE:
        print("smoke mode: freeze skipped")
        return
    s = load_summary()
    q3b = json.loads((ROOT / "results" / "q3_best.json").read_text())
    cfg = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head_before_freeze": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                                 cwd=ROOT).stdout.strip(),
        "classification": {
            "dataset": "UNSW-NB15 attack_cat (10 classes)", "refit_set": "TRAIN only (32,323 flows), seed 463",
            "candidates": {n: params()[n] for n in CANDIDATES},
            "preprocessing": {"LR": "preprocess.scaled (one-hot min_frequency 20; median, log1p, StandardScaler)",
                              "kNN": "preprocess.scaled", "trees": "preprocess.tree (one-hot; median impute)"},
            "selection_rule": f"weighted sum of normalised criteria, weights {WEIGHTS}; tie-break: {TIE_BREAK}",
            "criteria": {
                "performance": "mean Macro-F1 over 5-fold StratifiedGroupKFold on TRAIN (seed 463), min-max normalised",
                "robustness": "mean F1(eps)/F1(0) over eps in {0.1, 0.25, 0.5, 1.0} for x' = x*exp(eps*z) on VALIDATION "
                              f"numeric columns with > 5 distinct values, excluding header fields {HEADER_FIELDS}",
                "cost": "mean of min-max normalised log10 training seconds and log10 inference ms per 1k flows "
                        "(one thread)",
                "interpretability": {"scores": INTERP, "rubric": INTERP_RUBRIC},
                "complexity": {"scores": COMPLEX, "rubric": COMPLEX_RUBRIC}},
            "mcda_totals": s["q5_mcda_total"],
            "selected_model": s["q5_selected"],
            "test_metrics": ["Macro-F1 (labels = all 10 classes, zero_division=0)", "accuracy", "balanced accuracy",
                             "per-class F1"],
        },
        "regression_q3": {
            "dataset": "NVD CVSS v3.1 Primary, TEST = 2025 (6,000 CVEs)", "refit_set": "TRAIN 2021-2023 (24,000)",
            "candidates": q3b["params"], "tfidf_max_features": q3b["tfidf_max_features"], "ols_terms": q3b["ols_terms"],
            "selected_model": q3b["selected_by_val_mae"], "selection_rule": "lowest VALIDATION MAE",
            "test_metrics": ["MAE", "RMSE", "R2 (predictions clipped to [0, 10])"]},
        "split_files_sha256": {p.name: sha256(p) for p in sorted(SPLITS.glob("*.csv"))},
        "rule": "TEST is evaluated once, after this file is committed; no setting is changed afterwards.",
    }
    FROZEN.write_text(json.dumps(cfg, indent=2, default=float), encoding="utf-8")
    print(f"wrote {FROZEN} sha256={sha256(FROZEN)}\nCommit it now; then run `python src/q5.py test`.")


FROZEN_HASH = ROOT / "results" / "frozen_config.sha256"   # hash of the committed freeze file, for copies without .git


def _frozen_text_sha256():
    """SHA-256 of the freeze file with line endings normalised (a checkout may convert LF to CRLF)."""
    return hashlib.sha256(FROZEN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _frozen_committed():
    """Primary check: the freeze file is tracked by git and unchanged. Fallback for an unpacked archive without
    git: the file must match the hash recorded in results/frozen_config.sha256."""
    if not FROZEN.exists():
        return False, ""
    try:
        inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip() == "true"
    except OSError:                       # git not installed
        inside = False
    if inside:
        st = subprocess.run(["git", "status", "--porcelain", "--", str(FROZEN)], capture_output=True, text=True, cwd=ROOT)
        lg = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(FROZEN)], capture_output=True, text=True, cwd=ROOT)
        return st.stdout.strip() == "" and lg.stdout.strip() != "", lg.stdout.strip()
    if not FROZEN_HASH.exists():
        return False, ""
    recorded = FROZEN_HASH.read_text(encoding="utf-8").split()[0]
    ok = recorded == _frozen_text_sha256()
    if ok:
        print("warning: no git repository; freeze file verified against results/frozen_config.sha256 instead")
    return ok, "no-git (sha256 verified)"


def test():
    if SMOKE:
        sys.exit("refused: the TEST split is never used in smoke mode")
    ok, commit = _frozen_committed()
    if not ok:
        sys.exit("refused: results/frozen_config.json must exist and be committed unchanged before the test run")
    cfg = json.loads(FROZEN.read_text())
    d = load_unsw_splits()
    fitted = fitted_models(d)
    for n in CANDIDATES:    # the cached models must be the frozen ones
        m = fitted[n].named_steps["m"]
        for k, v in cfg["classification"]["candidates"][n].items():
            if hasattr(m, k):
                assert getattr(m, k) == v, (n, k)
    Xte, yte = d["test"][d["feats"]], d["test"][T]
    rows, per_class, preds = [], [], {}
    for n in CANDIDATES:
        p = fitted[n].predict(Xte)
        preds[n] = p
        rows.append({"model": n, "test_macro_f1": mf1(yte, p), "test_accuracy": accuracy_score(yte, p),
                     "test_balanced_accuracy": balanced_accuracy_score(yte, p)})
        f = precision_recall_fscore_support(yte, p, labels=CLASS_ORDER, zero_division=0)[2]
        per_class.append(pd.Series(f, index=CLASS_ORDER, name=n))
    s = load_summary()
    tab = pd.DataFrame(rows).set_index("model")
    tab["val_macro_f1"] = [s["q5_cost"][n]["val_macro_f1"] for n in CANDIDATES]
    tab["cv_macro_f1"] = [s["q5_cv"][n]["cv_macro_f1_mean"] for n in CANDIDATES]
    tab["selected"] = ["yes" if n == cfg["classification"]["selected_model"] else "" for n in CANDIDATES]
    ru.save_table(tab, "q5_test", f"Single TEST evaluation of the frozen candidates (UNSW-NB15, {len(yte):,} flows).")
    pc = pd.concat(per_class, axis=1)
    pc.insert(0, "support", yte.value_counts().reindex(CLASS_ORDER).fillna(0).astype(int))
    ru.save_table(pc, "q5_test_per_class", "TEST per-class F1 of the frozen candidates.")
    sel = cfg["classification"]["selected_model"]
    cm = pd.DataFrame(confusion_matrix(yte, preds[sel], labels=CLASS_ORDER), index=CLASS_ORDER, columns=CLASS_ORDER)
    cm.to_csv(ru.TABLES / "q5_test_confusion_selected.csv")

    # Q3: the six frozen regression models, refitted on TRAIN, scored once on the 2025 TEST split
    import q3
    from nvd_data import load_nvd_splits
    nd = load_nvd_splits()
    rrows = []
    for name, prm in cfg["regression_q3"]["candidates"].items():
        m = q3.fit_best(name, nd, prm)
        p = np.clip(m.predict(q3.X_of(nd["test"])), 0, 10)
        y = nd["test"]["score"]
        rrows.append({"model": name, "test MAE": mean_absolute_error(y, p), "test RMSE": root_mean_squared_error(y, p),
                      "test R2": r2_score(y, p)})
    rt = pd.DataFrame(rrows).set_index("model")
    both = nd["test"][nd["test"]["score_cna_reference"].notna()]
    rt.loc["CNA score vs NVD (reference)", "test MAE"] = mean_absolute_error(both["score"], both["score_cna_reference"])
    ru.save_table(rt, "q3_test", "Single TEST evaluation of the frozen Q3 regression models (NVD 2025, 6,000 CVEs).")
    kern = nd["test"]["description"].str.contains("following vulnerability has been resolved", case=False)
    save_summary({"q5_test": tab.drop(columns="selected").round(4).to_dict(orient="index"),
                  "q5_test_frozen_commit": commit, "q5_test_frozen_sha256": sha256(FROZEN),
                  "q5_test_class_counts": yte.value_counts().to_dict(),
                  "q3_test": rt.round(4).to_dict(orient="index"), "q3_test_cna_rows": len(both),
                  "q3_test_kernel_share": float(kern.mean())})
    print(tab.round(4).to_string(), pc.round(3).to_string(), rt.round(4).to_string(), sep="\n\n")


def checks():
    """Numbers used only in the report text, computed after the single TEST run (diagnostics only: nothing here
    changes a model or a setting). Needs `test` to have run."""
    s = load_summary()
    if "q5_test" not in s:
        sys.exit("run `python src/q5.py test` first")
    d = load_unsw_splits()
    fitted = fitted_models(d)
    out = {}
    dt = fitted["DecisionTree"].named_steps["m"]
    out["dt_depth"], out["dt_leaves"] = int(dt.get_depth()), int(dt.get_n_leaves())
    # k-NN: one thread (cost table) vs default threads (robustness table) breaks distance ties differently
    knn, Xva, yva = fitted["kNN"], d["val"][d["feats"]], d["val"][T]
    p_multi = knn.predict(Xva)
    with threadpool_limits(limits=1):
        p_one = knn.predict(Xva)
    out["knn_val_rows_differing_by_threads"] = int((p_multi != p_one).sum())
    out["class_share"] = {k: d[k][T].value_counts(normalize=True).round(4).to_dict() for k in ("train", "val", "test")}
    # ceiling on TEST: every feature-vector group gets its most common TEST label (uses TEST labels: a bound, not a model)
    te = d["test"]
    key = pd.util.hash_pandas_object(te[d["feats"]], index=False)
    nlab = te.groupby(key)[T].transform("nunique")
    maj = te.groupby(key)[T].agg(lambda v: v.value_counts().index[0])
    pred = key.map(maj)
    out["test_rows_in_conflict_groups"] = int((nlab > 1).sum())
    out["test_oracle_macro_f1"] = mf1(te[T], pred)
    out["test_oracle_accuracy"] = float((pred == te[T]).mean())
    out["cv_to_test_drop"] = {n: s["q5_cv"][n]["cv_macro_f1_mean"] - s["q5_test"][n]["test_macro_f1"] for n in CANDIDATES}
    cm = pd.read_csv(ru.TABLES / "q5_test_confusion_selected.csv", index_col=0)
    out["dt_test_dos_predicted"] = cm.loc["DoS"].to_dict()
    save_summary({"q5_text_checks": out})
    print(json.dumps(out, indent=2, default=float))


STAGES = {"cv": cv, "fit": fit, "robust": robust, "boot": boot, "mcda": mcda, "freeze": freeze, "test": test,
          "checks": checks}

if __name__ == "__main__":
    todo = sys.argv[1:] or ["cv", "fit", "robust", "boot", "mcda", "freeze"]
    for st in todo:
        t0 = time.perf_counter()
        print(f"\n===== Q5 {st} {'(SMOKE)' if SMOKE else ''} =====", flush=True)
        STAGES[st]()
        print(f"----- {st} done in {time.perf_counter() - t0:.0f}s", flush=True)
