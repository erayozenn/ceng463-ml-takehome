"""Question 3 - numerical regression, regularisation and generalisation (NVD CVSS v3.1 base score).

Run from the project root:
    python src/q3.py audit    # (a) splits, target, missing data, correlations, outliers
    python src/q3.py models   # (b, d) Dummy, OLS, Ridge, Lasso, decision tree, random forest -> results/q3_best.json
    python src/q3.py curves   # (c) complexity curves: tree depth, number of TF-IDF features
    python src/q3.py shrink   # (d) shrinkage paths, sparsity, correlated predictors (real pairs + controlled copy)
    python src/q3.py resid    # (e) metrics, prediction/residual plots, largest validation residuals
    python src/q3.py checks   # report checks from saved outputs only
    python src/q3.py          # all of the above, in sequence
Set Q3_SMOKE=1 for a quick run on small grids (outputs go to results/smoke_q3/, never into the report).

Protocol: hyperparameters of every model are chosen by forward-chaining cross-validation by year inside TRAIN
(fit 2021 -> score 2022; fit 2021-22 -> score 2023), scoring = MAE. The whole Pipeline (TF-IDF, one-hot, scaler)
is refitted inside each training fold. Models are then refitted on all of TRAIN and compared on VALIDATION (2024).
The TEST split (2025) is never loaded here. Predictions are clipped to the valid CVSS range [0, 10].
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Lasso, LinearRegression, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline, make_pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

import config  # noqa: E402
from config import ROOT, SEED  # noqa: E402
from nvd_data import COUNTS, NUMERIC, NVD_TARGET, load_nvd_splits  # noqa: E402
import report_utils as ru  # noqa: E402
from report_utils import PALETTE, TEXT2, plt  # noqa: E402

SMOKE = os.environ.get("Q3_SMOKE") == "1"
if SMOKE:   # keep smoke outputs out of the report folders
    _out = ROOT / "results" / "smoke_q3"
    ru.TABLES = ru.FIGURES = _out
    _out.mkdir(parents=True, exist_ok=True)
OUT_JSON = (ru.TABLES if SMOKE else ROOT / "results")
BEST_JSON = OUT_JSON / "q3_best.json"
SUMMARY_JSON = OUT_JSON / "q3_summary.json"

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning, message=".*infrequent.*")
Y = NVD_TARGET
NOISE_FLOOR_AUDIT = 1.07     # mean |NVD - CNA| over all double-scored CVEs (src/audit_nvd.py)

TFIDF_MAX = 20_000           # default vocabulary size (complexity parameter in the curve)
OLS_TERMS = 500              # OLS uses a reduced set: numerics + CWE + top-500 terms
CWE_MIN_FREQ = 10
N_JOBS = 6

RIDGE_ALPHAS = np.logspace(-2, 3, 11)
LASSO_ALPHAS = np.logspace(-5, -1, 9)
DT_GRID = {"model__max_depth": [4, 8, 12, 16, 24, 32, None], "model__min_samples_leaf": [1, 5, 20, 50]}
RF_GRID = {"model__max_features": ["sqrt", 0.05], "model__min_samples_leaf": [1, 5]}
RF_TREES = 200
DEPTHS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40, None]
N_FEATURES = [10, 30, 100, 300, 1000, 3000, 10000, 20000, 40000]
if SMOKE:
    RIDGE_ALPHAS, LASSO_ALPHAS = np.logspace(-1, 2, 4), np.logspace(-4, -2, 3)
    DT_GRID = {"model__max_depth": [4, 16], "model__min_samples_leaf": [5]}
    RF_GRID = {"model__max_features": ["sqrt"], "model__min_samples_leaf": [5]}
    RF_TREES, DEPTHS, N_FEATURES = 20, [2, 8, None], [30, 1000]


# ----------------------------------------------------------------------------------------------- helpers
def load_summary():
    return json.loads(SUMMARY_JSON.read_text()) if SUMMARY_JSON.exists() else {}


def save_summary(upd):
    s = load_summary()
    s.update(upd)
    SUMMARY_JSON.write_text(json.dumps(s, indent=2, default=float), encoding="utf-8")


def splits():
    d = load_nvd_splits()
    if SMOKE:   # 1/4 of every split, same years
        for k in ("train", "val"):
            d = {**d, k: d[k].sample(frac=0.25, random_state=SEED).sort_values("published").reset_index(drop=True)}
    return d


def X_of(df):
    return df[["description", "cwe"] + NUMERIC]


def pre(max_features=TFIDF_MAX, dense=False):
    """Unfitted preprocessor. TF-IDF rows are L2-normalised (not rescaled further); CWE one-hot with a
    'missing' category and an 'infrequent' bucket for CWEs seen < 10 times in the training fold; text-derived
    numerics -> log1p -> StandardScaler (so the Ridge/Lasso penalty treats them on a comparable scale)."""
    return ColumnTransformer([
        ("txt", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=5, max_features=max_features,
                                dtype=np.float64), "description"),
        ("cwe", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=CWE_MIN_FREQ)),
         ["cwe"]),
        ("num", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()),
         NUMERIC),
    ], sparse_threshold=0.0 if dense else 1.0)


def year_folds(train):
    """Forward-chaining CV inside TRAIN: (2021 -> 2022), (2021-22 -> 2023)."""
    yr = train["year"].to_numpy()
    return [(np.where(yr == 2021)[0], np.where(yr == 2022)[0]),
            (np.where(yr <= 2022)[0], np.where(yr == 2023)[0])]


def clip(p):
    return np.clip(p, 0.0, 10.0)


def scores(y, p):
    p = clip(p)
    return {"MAE": mean_absolute_error(y, p), "RMSE": root_mean_squared_error(y, p), "R2": r2_score(y, p)}


def model_specs():
    """name -> (pipeline, grid). Grids are searched with the same forward-chaining CV."""
    return {
        "Dummy (mean)": (Pipeline([("pre", pre()), ("model", DummyRegressor(strategy="mean"))]), {}),
        "OLS (reduced)": (Pipeline([("pre", pre(OLS_TERMS, dense=True)), ("model", LinearRegression())]), {}),
        "Ridge": (Pipeline([("pre", pre()), ("model", Ridge(random_state=SEED))]),
                  {"model__alpha": list(RIDGE_ALPHAS)}),
        "Lasso": (Pipeline([("pre", pre()), ("model", Lasso(max_iter=20_000, tol=1e-4, random_state=SEED))]),
                  {"model__alpha": list(LASSO_ALPHAS)}),
        "Decision tree": (Pipeline([("pre", pre()), ("model", DecisionTreeRegressor(random_state=SEED))]), DT_GRID),
        "Random forest": (Pipeline([("pre", pre()), ("model", RandomForestRegressor(
            n_estimators=RF_TREES, n_jobs=N_JOBS, random_state=SEED))]), RF_GRID),
    }


def fit_best(name, d, params=None):
    """Refit one model on all TRAIN with given (or default) params; returns the fitted pipeline."""
    pipe, _ = model_specs()[name]
    if params:
        pipe.set_params(**params)
    return pipe.fit(X_of(d["train"]), d["train"][Y])


def best_params():
    return json.loads(BEST_JSON.read_text())["params"]


# ------------------------------------------------------------------------------------------------- (a)
def audit():
    d = splits()
    info = d["info"]
    sizes = pd.DataFrame({k: d[k]["year"].value_counts().sort_index() for k in ("train", "val", "test")}).fillna(0)
    sizes = sizes.astype(int)
    sizes.loc["total"] = sizes.sum()
    sizes["pool (after dedup)"] = pd.Series(info["pool_rows_per_year"]).reindex(sizes.index[:-1]).tolist() + \
        [info["rows_after_dedup"]]
    ru.save_table(sizes, "q3a_split_sizes", "NVD rows per publication year and split (seed 463).", float_format="%d")

    tr, va = d["train"], d["val"]
    # target distribution (TRAIN and VALIDATION only; TEST labels are not inspected)
    rows = {}
    for k, df in (("TRAIN", tr), ("VALIDATION", va)):
        y = df[Y]
        vc = y.value_counts(normalize=True)
        rows[k] = {"n": len(y), "mean": y.mean(), "sd": y.std(), "median": y.median(), "min": y.min(),
                   "max": y.max(), "skew": y.skew(), "distinct values": y.nunique(), "top-5 share": vc.head(5).sum(),
                   "share >= 9.0 (critical)": (y >= 9).mean(), "share < 4.0 (low)": (y < 4).mean()}
    tdist = pd.DataFrame(rows)
    ru.save_table(tdist, "q3a_target", "Target (NVD CVSS v3.1 base score) distribution.")
    top_vals = tr[Y].value_counts().head(8)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    bins = np.arange(0, 10.2, 0.1)
    ax[0].hist(tr[Y], bins=bins, color=PALETTE[0])
    ax[0].set(xlabel="CVSS v3.1 base score", ylabel="CVEs", title="TRAIN target (bin width 0.1)")
    for k, df, c in (("TRAIN", tr, PALETTE[0]), ("VALIDATION", va, PALETTE[1])):
        ax[1].plot(np.sort(df[Y]), np.linspace(0, 1, len(df)), color=c, label=k)
    ax[1].set(xlabel="CVSS v3.1 base score", ylabel="cumulative share", title="TRAIN vs VALIDATION")
    ax[1].legend()
    ru.save_fig(fig, "q3a_target")

    # missing data and data-quality flags
    miss = {}
    for k, df in (("TRAIN", tr), ("VALIDATION", va)):
        miss[k] = {"description empty": int((df["description"].str.strip() == "").sum()),
                   "CVSS score/vector in text (masked)": df["cvss_in_text"].mean(),
                   "CNA CWE missing": df["cwe"].isna().mean(),
                   "CNA CWE = NVD-CWE-noinfo/Other": df["cwe"].isin(["NVD-CWE-noinfo", "NVD-CWE-Other"]).mean(),
                   "CNA gave > 1 CWE (first kept)": (df["n_cwe_cna"] > 1).mean(),
                   "has NVD/ADP CWE (excluded)": df["has_non_cna_cwe"].mean(),
                   "CNA v3.1 score present (reference only)": df["score_cna_reference"].notna().mean()}
    miss = pd.DataFrame(miss)
    ru.save_table(miss, "q3a_missing", "Missing data and excluded late fields (shares unless stated).")

    # correlations among numeric predictors and with the target (TRAIN)
    num = tr[NUMERIC].copy()
    num[COUNTS] = np.log1p(num[COUNTS])
    corr = pd.concat([num, tr[Y]], axis=1).corr(method="pearson")
    ru.save_table(corr, "q3a_corr", "Pearson correlations on TRAIN (counts log1p-transformed).", float_format="%.2f")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(corr.iat[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title("Numeric predictors and target (TRAIN)")
    ru.save_fig(fig, "q3a_corr")
    off = corr.drop(index=Y, columns=Y).where(~np.eye(len(NUMERIC), dtype=bool)).abs().stack()
    top_pairs = off[off.index.get_level_values(0) < off.index.get_level_values(1)].sort_values(ascending=False)

    # outliers: IQR rule on raw counts; CVSS < 2 and = 10 extremes
    out = {}
    for c in COUNTS:
        q1, q3 = tr[c].quantile([0.25, 0.75])
        hi = q3 + 3 * (q3 - q1)
        out[c] = {"median": tr[c].median(), "Q3 + 3 IQR": hi, "rows above": int((tr[c] > hi).sum()),
                  "share above": (tr[c] > hi).mean(), "max": tr[c].max(),
                  "mean target above": tr.loc[tr[c] > hi, Y].mean(), "mean target rest": tr.loc[tr[c] <= hi, Y].mean()}
    out = pd.DataFrame(out)
    ru.save_table(out, "q3a_outliers", "Outlier audit of text-derived counts on TRAIN (kept; log1p in the pipeline).")
    longest = tr.loc[tr["n_words"].idxmax()]
    most_digits = tr.loc[tr["n_digits"].idxmax()]

    # CNA description templates per publication year (label-free row counts, so TEST years may be counted):
    # template phrases are real publication-time text, but their frequency drifts over time
    templ = {"Android ('... privileges needed ... for exploitation')": r"needed for exploitation",
             "VulDB ('VDB-<id>')": r"\bVDB-\d+", "'... was discovered to contain ...'": r"discovered to contain",
             "Oracle ('Easily exploitable vulnerability allows ...')": r"easily exploitable vulnerability",
             "Linux kernel ('the following vulnerability has been resolved')": r"following vulnerability has been resolved"}
    pool = d["pool"]
    tt = pd.DataFrame({k: pool.loc[pool["description"].str.contains(v, case=False, regex=True), "year"]
                       .value_counts().reindex(sorted(pool["year"].unique()), fill_value=0) for k, v in templ.items()}).T
    tt.loc["all rows"] = pool["year"].value_counts().sort_index()
    ru.save_table(tt, "q3a_templates", "CNA description templates: rows per publication year (deduplicated pool).",
                  float_format="%d")

    # human scorer disagreement on the SAME VALIDATION rows (reference for interpreting MAE)
    both = va[va["score_cna_reference"].notna()]
    floor = {"rows": len(both), "MAE NVD vs CNA": mean_absolute_error(both[Y], both["score_cna_reference"]),
             "identical share": (both[Y] == both["score_cna_reference"]).mean()}

    save_summary({
        "q3_info": info, "q3_split_sizes": {k: len(d[k]) for k in ("train", "val", "test")},
        "q3_target_top_values": {str(k): int(v) for k, v in top_vals.items()},
        "q3_numeric_top_corr_pairs": {f"{a} ~ {b}": v for (a, b), v in top_pairs.head(6).items()},
        "q3_corr_with_target": corr[Y].drop(Y).sort_values().to_dict(),
        "q3_longest_description": {"id": longest["id"], "n_words": int(longest["n_words"]), Y: longest[Y]},
        "q3_most_digits": {"id": most_digits["id"], "n_digits": int(most_digits["n_digits"]), Y: most_digits[Y],
                           "start": most_digits["description"][:160]},
        "q3_val_human_disagreement": floor,
    })
    print(sizes, tdist, miss, out, sep="\n\n")
    print("human disagreement on VALIDATION rows:", floor)


# --------------------------------------------------------------------------------------------- (b), (d)
def models():
    d = splits()
    tr, va = d["train"], d["val"]
    Xtr, ytr, Xva, yva = X_of(tr), tr[Y], X_of(va), va[Y]
    folds = year_folds(tr)
    rows, params, cv_tables = {}, {}, []
    for name, (pipe, grid) in model_specs().items():
        t0 = time.perf_counter()
        gs = GridSearchCV(pipe, grid, cv=folds, scoring={"MAE": "neg_mean_absolute_error",
                                             "RMSE": "neg_root_mean_squared_error"},
                          refit="MAE", n_jobs=1 if name == "Random forest" else N_JOBS, return_train_score=True)
        gs.fit(Xtr, ytr)
        elapsed = time.perf_counter() - t0
        res = pd.DataFrame(gs.cv_results_)
        pcols = [c for c in res.columns if c.startswith("param_")]
        cv = res[pcols + ["mean_train_MAE", "mean_test_MAE", "mean_test_RMSE", "std_test_MAE"]].copy()
        cv[["mean_train_MAE", "mean_test_MAE", "mean_test_RMSE"]] *= -1
        cv.insert(0, "model", name)
        cv_tables.append(cv)
        best = gs.best_estimator_
        p_tr, p_va = best.predict(Xtr), best.predict(Xva)
        bp = dict(gs.best_params_)
        params[name] = bp
        r = {f"TRAIN {k}": v for k, v in scores(ytr, p_tr).items()}
        r |= {f"VAL {k}": v for k, v in scores(yva, p_va).items()}
        r["CV MAE"] = -gs.best_score_
        r["refit s"] = gs.refit_time_
        r["search s"] = elapsed
        r["best params"] = ", ".join(f"{k.split('__')[1]}={v}" for k, v in bp.items()) or "-"
        if name.startswith("OLS"):
            Z = best.named_steps["pre"].transform(Xtr)
            Z1 = np.column_stack([np.ones(len(Z)), Z])
            s = np.linalg.svd(Z1, compute_uv=False)
            r["best params"] = f"p={Z.shape[1]}"
            save_summary({"q3_ols_design": {"n": Z1.shape[0], "columns_incl_intercept": Z1.shape[1],
                                            "rank": int(np.linalg.matrix_rank(Z1)),
                                            "condition_number": float(s[0] / s[-1]),
                                            "condition_number_nonzero_sv": float(s[0] / s[s > s[0] * 1e-12][-1])}})
        rows[name] = r
        print(f"{name:15s} VAL MAE {r['VAL MAE']:.3f}  CV {r['CV MAE']:.3f}  {r['best params']}  ({elapsed:.0f}s)",
              flush=True)

    comp = pd.DataFrame(rows).T
    ru.save_table(comp.drop(columns=["search s"]), "q3_compare",
                  "Q3 models: TRAIN and VALIDATION (2024) metrics in CVSS points; CV = forward-chaining MAE.")
    cvt = pd.concat(cv_tables, ignore_index=True)
    cvt.to_csv(ru.TABLES / "q3_cv_results.csv", index=False)
    winner = comp["VAL MAE"].astype(float).idxmin()
    BEST_JSON.write_text(json.dumps({"params": params, "selected_by_val_mae": winner,
                                     "tfidf_max_features": TFIDF_MAX, "ols_terms": OLS_TERMS,
                                     "note": "hyperparameters by forward-chaining CV inside TRAIN; refit on TRAIN"},
                                    indent=2, default=float), encoding="utf-8")
    save_summary({"q3_compare": comp.drop(columns=["best params"]).astype(float).round(4).to_dict(orient="index"),
                  "q3_selected": winner})
    print(comp.drop(columns=["best params"]).astype(float).round(3))


# ------------------------------------------------------------------------------------------------- (c)
def curves():
    d = splits()
    tr, va = d["train"], d["val"]
    Xtr, ytr, Xva, yva = X_of(tr), tr[Y], X_of(va), va[Y]
    bp = best_params()

    # (i) decision-tree depth: preprocessor fitted once on TRAIN (same as refitting it in every pipeline)
    pp = pre().fit(Xtr)
    Ztr, Zva = pp.transform(Xtr), pp.transform(Xva)
    dep = []
    for depth in DEPTHS:
        m = DecisionTreeRegressor(max_depth=depth, random_state=SEED).fit(Ztr, ytr)
        dep.append({"max_depth": "full" if depth is None else depth, "leaves": m.get_n_leaves(),
                    "train MAE": mean_absolute_error(ytr, m.predict(Ztr)),
                    "val MAE": mean_absolute_error(yva, m.predict(Zva))})
    dep = pd.DataFrame(dep)
    ru.save_table(dep.set_index("max_depth"), "q3c_depth", "Decision-tree complexity curve (MAE, CVSS points).")

    # (ii) number of TF-IDF features: OLS (min-norm least squares via LSQR) vs Ridge at the CV-chosen alpha
    ridge_alpha = bp["Ridge"]["model__alpha"]
    feat = []
    for k in N_FEATURES:
        pk = pre(k).fit(Xtr)
        Ztr_k, Zva_k = pk.transform(Xtr), pk.transform(Xva)
        p = Ztr_k.shape[1]
        vocab = len(pk.named_transformers_["txt"].vocabulary_)
        row = {"tfidf max_features": k, "tfidf terms used": vocab, "p (all columns)": p}
        for name, m in (("OLS", LinearRegression(tol=1e-10)), ("Ridge", Ridge(alpha=ridge_alpha))):
            m.fit(Ztr_k, ytr)
            row[f"{name} train MAE"] = mean_absolute_error(ytr, clip(m.predict(Ztr_k)))
            row[f"{name} val MAE"] = mean_absolute_error(yva, clip(m.predict(Zva_k)))
        feat.append(row)
        print(row, flush=True)
        if vocab < k:   # vocabulary (min_df=5) exhausted: a larger k gives the same matrix
            break
    feat = pd.DataFrame(feat)
    ru.save_table(feat.set_index("tfidf max_features"), "q3c_features",
                  f"Feature-count complexity curve; Ridge alpha={ridge_alpha:g}; n_train={len(tr)}.")

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    xs = np.arange(len(dep))
    ax[0].plot(xs, dep["train MAE"], "o-", color=PALETTE[0], label="TRAIN")
    ax[0].plot(xs, dep["val MAE"], "o-", color=PALETTE[1], label="VALIDATION")
    ax[0].set_xticks(xs, dep["max_depth"].astype(str), rotation=45)
    ax[0].set(xlabel="max_depth", ylabel="MAE (CVSS points)", title="Decision tree: depth")
    ax[0].legend()
    for name, ls in (("OLS", "-"), ("Ridge", "--")):
        ax[1].plot(feat["p (all columns)"], feat[f"{name} train MAE"], ls, marker="o", color=PALETTE[0],
                   label=f"{name} TRAIN")
        ax[1].plot(feat["p (all columns)"], feat[f"{name} val MAE"], ls, marker="o", color=PALETTE[1],
                   label=f"{name} VALIDATION")
    ax[1].axvline(len(tr), color=TEXT2, lw=0.8, ls=":")
    ax[1].text(len(tr), ax[1].get_ylim()[1], " p = n", color=TEXT2, va="top", fontsize=7)
    ax[1].set_xscale("log")
    ax[1].set(xlabel="number of features p (log)", ylabel="MAE (CVSS points)", title="Linear models: features")
    ax[1].legend(fontsize=7)
    ru.save_fig(fig, "q3c_complexity")
    save_summary({"q3c_depth": dep.to_dict(orient="records"), "q3c_features": feat.to_dict(orient="records")})
    print(dep, feat, sep="\n\n")


# ------------------------------------------------------------------------------------------------- (d)
def shrink():
    d = splits()
    tr, va = d["train"], d["val"]
    Xtr, ytr, Xva, yva = X_of(tr), tr[Y], X_of(va), va[Y]
    bp = best_params()
    a_r, a_l = bp["Ridge"]["model__alpha"], bp["Lasso"]["model__alpha"]
    pp = pre().fit(Xtr)
    full = pp.get_feature_names_out().astype(str)
    names = np.array([n.split("__", 1)[1] for n in full])
    Ztr, Zva = pp.transform(Xtr).tocsc(), pp.transform(Xva).tocsc()

    # paths over alpha (warm-started Lasso); MAE and number of non-zero coefficients
    r_alphas = np.logspace(-3, 4, 22 if not SMOKE else 5)
    l_alphas = np.logspace(-5.5, -0.5, 22 if not SMOKE else 5)
    path, coefs = [], {"Ridge": [], "Lasso": []}
    for a in r_alphas:
        m = Ridge(alpha=a).fit(Ztr, ytr)
        coefs["Ridge"].append(m.coef_)
        path.append({"model": "Ridge", "alpha": a, "nonzero": int((np.abs(m.coef_) > 1e-8).sum()),
                     "l2 norm": np.linalg.norm(m.coef_),
                     "train MAE": mean_absolute_error(ytr, clip(m.predict(Ztr))),
                     "val MAE": mean_absolute_error(yva, clip(m.predict(Zva)))})
    las = Lasso(max_iter=20_000, tol=1e-4, warm_start=True)
    for a in l_alphas[::-1]:          # large -> small alpha, warm start
        las.set_params(alpha=a).fit(Ztr, ytr)
        coefs["Lasso"].append(las.coef_.copy())
        path.append({"model": "Lasso", "alpha": a, "nonzero": int((las.coef_ != 0).sum()),
                     "l2 norm": np.linalg.norm(las.coef_),
                     "train MAE": mean_absolute_error(ytr, clip(las.predict(Ztr))),
                     "val MAE": mean_absolute_error(yva, clip(las.predict(Zva)))})
    path = pd.DataFrame(path)
    path.to_csv(ru.TABLES / "q3d_paths.csv", index=False)
    coefs["Lasso"] = coefs["Lasso"][::-1]

    ridge = Ridge(alpha=a_r).fit(Ztr, ytr)
    lasso = Lasso(alpha=a_l, max_iter=20_000, tol=1e-4).fit(Ztr, ytr)
    cmp = pd.DataFrame({"Ridge": ridge.coef_, "Lasso": lasso.coef_}, index=names)
    nz = {"Ridge nonzero": int((np.abs(ridge.coef_) > 1e-8).sum()), "Lasso nonzero": int((lasso.coef_ != 0).sum()),
          "p": len(names), "Ridge alpha": a_r, "Lasso alpha": a_l,
          "Ridge |coef| < 0.01": int((np.abs(ridge.coef_) < 0.01).sum())}
    top = pd.concat([cmp.sort_values("Ridge").head(10), cmp.sort_values("Ridge").tail(10)])
    ru.save_table(top, "q3d_top_coefs", "Ten most negative and positive Ridge coefficients and the Lasso coefficient of "
                  f"the same feature (alpha_R={a_r:g}, alpha_L={a_l:g}).")
    lasso_top = cmp[cmp["Lasso"] != 0].reindex(cmp["Lasso"].abs().sort_values(ascending=False).index[:15])

    # path figure: MAE vs alpha, sparsity, coefficient paths of the 8 largest Ridge coefficients
    track = cmp["Ridge"].abs().sort_values(ascending=False).index[:8]
    tidx = [int(np.where(names == t)[0][0]) for t in track]
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.5))
    for (mname, al, best), col in zip((("Ridge", r_alphas, a_r), ("Lasso", l_alphas, a_l)), (0, 1)):
        sub = path[path["model"] == mname].sort_values("alpha")
        ax[0, col].plot(sub["alpha"], sub["train MAE"], "o-", ms=3, color=PALETTE[0], label="TRAIN")
        ax[0, col].plot(sub["alpha"], sub["val MAE"], "o-", ms=3, color=PALETTE[1], label="VALIDATION")
        ax[0, col].axvline(best, color=TEXT2, ls=":", lw=0.8)
        ax[0, col].set(xscale="log", xlabel="alpha", ylabel="MAE", title=f"{mname}: error vs alpha (CV choice dotted)")
        ax[0, col].legend(fontsize=7)
        C = np.array(coefs[mname])
        for j, (t, i) in enumerate(zip(track, tidx)):
            ax[1, col].plot(al, C[:, i], lw=1.2, color=plt.cm.tab10(j), label=t if col == 0 else None)
        ax[1, col].axvline(best, color=TEXT2, ls=":", lw=0.8)
        ax[1, col].set(xscale="log", xlabel="alpha", ylabel="coefficient", title=f"{mname}: coefficient paths")
        if mname == "Lasso":
            a2 = ax[1, col].twinx()
            a2.plot(sub["alpha"], sub["nonzero"], color="black", lw=1, ls="--")
            a2.set_ylabel("non-zero coefficients (dashed)")
            a2.set_yscale("log")
            a2.grid(False)
    ax[1, 0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    ru.save_fig(fig, "q3d_shrinkage")

    # correlated predictors (1): most correlated TF-IDF column pairs among the 1,500 most frequent terms
    def nested(a, b):     # one term's tokens contained in the other's ("site" ~ "cross site"): trivial pair
        ta, tb = set(a.split()), set(b.split())
        return ta <= tb or tb <= ta

    txt = np.where(np.char.startswith(full, "txt__"))[0]
    df_cnt = np.asarray((Ztr[:, txt] > 0).sum(axis=0)).ravel()
    keep = txt[np.argsort(df_cnt)[::-1][:1500 if not SMOKE else 300]]
    M = Ztr[:, keep].toarray()
    R = np.corrcoef(M, rowvar=False)
    iu = np.triu_indices_from(R, k=1)
    order = np.argsort(np.abs(R[iu]))[::-1]
    n_r90 = int((np.abs(R[iu]) > 0.9).sum())
    # many |r| = 1 pairs are fixed template phrases with near-zero weight; keep pairs where at least one term
    # carries weight (|Ridge coef| >= 0.3), so shrinkage differences between Ridge and Lasso are visible
    pairs = []
    for o in order:
        i, j = keep[iu[0][o]], keep[iu[1][o]]
        a, b = names[i], names[j]
        if nested(a, b) or max(abs(ridge.coef_[i]), abs(ridge.coef_[j])) < 0.3:
            continue
        pairs.append({"term A": a, "term B": b, "r": R[iu[0][o], iu[1][o]],
                      "Ridge A": ridge.coef_[i], "Ridge B": ridge.coef_[j],
                      "Lasso A": lasso.coef_[i], "Lasso B": lasso.coef_[j]})
        if len(pairs) == 10:
            break
    pairs = pd.DataFrame(pairs)
    contained = sum(nested(names[keep[iu[0][o]]], names[keep[iu[1][o]]]) for o in order[:200])
    ru.save_table(pairs, "q3d_corr_pairs", "Most correlated TF-IDF term pairs on TRAIN among the 1,500 most frequent "
                  "terms (excluding nested terms; at least one |Ridge coef| >= 0.3) and their Ridge / Lasso "
                  "coefficients.", index=False)

    # correlated predictors (2): controlled duplicate of one strong column (exact copy and r ~ 0.99 copy)
    j = int(np.argmax(np.abs(lasso.coef_)))
    rng = np.random.default_rng(SEED)
    col = Ztr[:, j].toarray().ravel()
    col_va = Zva[:, j].toarray().ravel()
    noise_sd = 0.1 * col.std()
    near_tr = col + rng.normal(0, noise_sd, len(col))
    near_va = col_va + rng.normal(0, noise_sd, len(col_va))
    ctrl = []
    for label, add_tr, add_va in (("original", None, None), ("+ exact copy", col, col_va),
                                  ("+ noisy copy", near_tr, near_va)):
        A = Ztr if add_tr is None else sp.hstack([Ztr, sp.csc_matrix(add_tr[:, None])]).tocsc()
        B = Zva if add_va is None else sp.hstack([Zva, sp.csc_matrix(add_va[:, None])]).tocsc()
        r_copy = np.nan if add_tr is None else np.corrcoef(col, add_tr)[0, 1]
        for mname, m in (("Ridge", Ridge(alpha=a_r)), ("Lasso", Lasso(alpha=a_l, max_iter=20_000, tol=1e-4))):
            m.fit(A, ytr)
            ctrl.append({"setting": label, "model": mname, "r(original, copy)": r_copy,
                         "coef original": m.coef_[j], "coef copy": np.nan if add_tr is None else m.coef_[-1],
                         "sum": m.coef_[j] + (0 if add_tr is None else m.coef_[-1]),
                         "val MAE": mean_absolute_error(yva, clip(m.predict(B)))})
    ctrl = pd.DataFrame(ctrl)
    ru.save_table(ctrl.set_index(["setting", "model"]), "q3d_duplicate",
                  f"Controlled correlated-predictor demo: column '{names[j]}' duplicated.")

    save_summary({"q3d_sparsity": nz, "q3d_duplicate_feature": names[j],
                  "q3d_lasso_top": lasso_top.round(4).to_dict(orient="index"),
                  "q3d_top_pairs_contained_in_top200": contained, "q3d_pairs_abs_r_above_0.9": n_r90,
                  "q3d_lasso_nonzero_by_type": {k: int(((lasso.coef_ != 0) & np.char.startswith(full, k)).sum())
                                                for k in ("txt__", "cwe__", "num__")}})
    print(nz, top, pairs, ctrl, sep="\n\n")


# ------------------------------------------------------------------------------------------------- (e)
def resid():
    d = splits()
    tr, va = d["train"], d["val"]
    best = json.loads(BEST_JSON.read_text())
    name = best["selected_by_val_mae"]
    m = fit_best(name, d, best["params"][name])
    p = clip(m.predict(X_of(va)))
    y = va[Y].to_numpy()
    r = y - p
    summ = load_summary()
    floor = summ["q3_val_human_disagreement"]

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
    ax[0].scatter(y, p, s=3, alpha=0.15, color=PALETTE[0], linewidths=0)
    ax[0].plot([0, 10], [0, 10], color=TEXT2, lw=0.8)
    ax[0].set(xlabel="actual CVSS", ylabel="predicted CVSS", xlim=(0, 10.3), ylim=(0, 10.3),
              title=f"{name}: predicted vs actual (VALIDATION)")
    ax[1].scatter(p, r, s=3, alpha=0.15, color=PALETTE[0], linewidths=0)
    ax[1].axhline(0, color=TEXT2, lw=0.8)
    xs = np.linspace(p.min(), p.max(), 60)
    for v, c in ((9.8, PALETTE[1]), (7.5, PALETTE[2]), (5.3, PALETTE[3])):
        ax[1].plot(xs, v - xs, lw=0.7, ls="--", color=c, label=f"true = {v}")
    ax[1].set(xlabel="predicted CVSS", ylabel="residual (actual - predicted)", title="Residuals vs predictions")
    ax[1].legend(fontsize=7, title="residual = true - pred", title_fontsize=7)
    ru.save_fig(fig, "q3e_residuals")

    # residual pattern by actual-score band (regression towards the mean) and by input characteristics
    bands = pd.cut(y, [0, 4, 7, 9, 10.01], right=False, labels=["low <4", "medium 4-6.9", "high 7-8.9",
                                                                  "critical >=9"])
    by_band = pd.DataFrame({"band": bands, "r": r, "abs": np.abs(r)}).groupby("band", observed=True).agg(
        n=("r", "size"), mean_residual=("r", "mean"), MAE=("abs", "mean"))
    words_q = pd.qcut(va["n_words"], 4)
    by_words = pd.DataFrame({"q": words_q.astype(str), "abs": np.abs(r)}).groupby("q").agg(
        n=("abs", "size"), MAE=("abs", "mean"))
    by_cwe = pd.DataFrame({"g": np.where(va["cwe"].isna(), "CNA CWE missing", "CNA CWE present"),
                           "abs": np.abs(r)}).groupby("g").agg(n=("abs", "size"), MAE=("abs", "mean"))
    kernel = va["description"].str.contains("following vulnerability has been resolved", case=False)
    by_tmpl = pd.DataFrame({"g": np.where(kernel, "Linux kernel template (absent from TRAIN)", "other"),
                            "abs": np.abs(r), "r": r}).groupby("g").agg(n=("abs", "size"), MAE=("abs", "mean"),
                                                                        mean_residual=("r", "mean"))
    ru.save_table(by_band, "q3e_by_band", f"{name} VALIDATION residuals by actual severity band "
                  "(residual = actual - predicted).")
    ru.save_table(pd.concat({"description words (quartile)": by_words, "CWE": by_cwe,
                             "template": by_tmpl.drop(columns="mean_residual")}), "q3e_by_input",
                  f"{name} VALIDATION MAE by input characteristic.")

    k = 12
    idx = np.argsort(-np.abs(r))[:k]
    big = va.iloc[idx][["id", "cwe", "n_words", "score_cna_reference", "description"]].copy()
    big.insert(1, "actual", y[idx])
    big.insert(2, "predicted", p[idx])
    big.insert(3, "residual", r[idx])
    big["description"] = big["description"].str.slice(0, 220)
    big.to_csv(ru.TABLES / "q3e_largest_residuals.csv", index=False)
    short = big.drop(columns=["description"]).set_index("id")
    ru.save_table(short, "q3e_largest_residuals", f"{k} largest absolute VALIDATION residuals ({name}).")

    met = {"model": name, **scores(y, p), "share |res| > 2": float((np.abs(r) > 2).mean()),
           "pred range": [float(p.min()), float(p.max())], "pred sd": float(p.std()), "actual sd": float(y.std()),
           "val human MAE (NVD vs CNA, same rows)": floor["MAE NVD vs CNA"]}
    save_summary({"q3e": met, "q3e_by_band": by_band.round(4).to_dict(orient="index"),
                  "q3e_by_cwe": by_cwe.round(4).to_dict(orient="index"),
                  "q3e_by_template": by_tmpl.round(4).to_dict(orient="index"),
                  "q3e_kernel_train_rows": int(tr["description"].str.contains(
                      "following vulnerability has been resolved", case=False).sum())})
    print(met, by_band, by_words, by_cwe, by_tmpl, short, sep="\n\n")
    with pd.option_context("display.max_colwidth", 220):
        print(big[["id", "actual", "predicted", "description"]].to_string())


# ---------------------------------------------------------------------------------------------- checks
def checks():
    s = load_summary()
    sz = s["q3_split_sizes"]
    assert sz == {"train": 24_000, "val": 6_000, "test": 6_000} or SMOKE, sz
    for k in ("train", "val", "test"):
        ids = pd.read_csv(config.SPLITS / f"nvd_{k}_ids.csv")["id"]
        assert ids.is_unique
    a, b, c = (set(pd.read_csv(config.SPLITS / f"nvd_{k}_ids.csv")["id"]) for k in ("train", "val", "test"))
    assert not (a & b or a & c or b & c), "CVE in two splits"
    comp = pd.DataFrame(s["q3_compare"]).T
    assert comp["VAL MAE"].idxmin() == s["q3_selected"]
    if not SMOKE:
        text_checks(s)
    print("Q3 checks passed. VAL MAE:", comp["VAL MAE"].round(3).to_dict())


def text_checks(s):
    """Numbers that appear only in the report text (report/sections/*), recomputed from outputs and splits."""
    T = ru.TABLES
    near = lambda a, b, tol=0.0051: abs(float(a) - b) <= tol  # noqa: E731
    # validation-optimal alpha on the path vs the CV choice
    p = pd.read_csv(T / "q3d_paths.csv")
    r_opt = p[p.model == "Ridge"].loc[lambda x: x["val MAE"].idxmin()]
    l_opt = p[p.model == "Lasso"].loc[lambda x: x["val MAE"].idxmin()]
    assert near(r_opt.alpha, 2.15) and near(r_opt["val MAE"], 0.931)
    assert near(l_opt.alpha * 1e5, 8.48, 0.01) and near(l_opt["val MAE"], 0.925) and l_opt.nonzero == 1981
    d = load_nvd_splits()
    tr, va = d["train"], d["val"]
    assert ((tr.year == 2021).sum(), (tr.year <= 2022).sum()) == (5466, 14150)      # CV training-fold sizes
    kern = va.description.str.contains("following vulnerability has been resolved", case=False)
    assert kern.sum() == 1061 and near(kern.mean(), 0.177, 0.0005)
    csrf = tr.loc[tr.description.str.contains("cross-site request forgery", case=False), Y]
    assert len(csrf) == 643 and near((csrf == 8.8).mean(), 0.649, 0.0005) and near((csrf == 4.3).mean(), 0.152, 0.0005)
    dsc = tr.description.str.lower()
    sqli = dsc.str.contains("sql injection")
    restr = dsc.str.contains(r"privileged|administrator|high privilege|authenticated|admin ")
    a, b = tr.loc[sqli & restr, Y], tr.loc[sqli & ~restr, Y]
    assert sqli.sum() == 1519 and near((sqli & restr).sum() / sqli.sum(), 0.182, 0.0005)
    assert near(a.mean(), 8.14) and near(b.mean(), 8.75) and near((a < 5).mean(), 0.061, 0.0005)
    assert (tr[Y] == 9.8).sum() == 3384 and near((tr[Y] == 9.8).mean(), 0.141, 0.0005)
    big = pd.read_csv(T / "q3e_largest_residuals.csv")
    assert (big.residual < 0).all() and big.actual.between(2.0, 4.7).all()
    cna = big.score_cna_reference.dropna()
    assert len(cna) == 8 and (cna <= 4.3).sum() == 7
    # numbers quoted from the summary
    assert s["q3d_pairs_abs_r_above_0.9"] == 401
    assert s["q3d_lasso_nonzero_by_type"] == {"txt__": 317, "cwe__": 73, "num__": 14}
    assert s["q3_ols_design"]["rank"] == 635 and s["q3_ols_design"]["columns_incl_intercept"] == 637
    assert near(s["q3_val_human_disagreement"]["MAE NVD vs CNA"], 1.32) and \
        s["q3_val_human_disagreement"]["rows"] == 3726
    assert s["q3_info"]["rows_with_cvss_in_text_masked"] == 188 and s["q3_info"]["rows_after_dedup"] == 98398
    print("Q3 text checks passed.")


STAGES = {"audit": audit, "models": models, "curves": curves, "shrink": shrink, "resid": resid, "checks": checks}

if __name__ == "__main__":
    todo = sys.argv[1:] or list(STAGES)
    for st in todo:
        t0 = time.perf_counter()
        print(f"\n===== Q3 {st} {'(SMOKE)' if SMOKE else ''} =====", flush=True)
        STAGES[st]()
        print(f"----- {st} done in {time.perf_counter() - t0:.0f}s", flush=True)
