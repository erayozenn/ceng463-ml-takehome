"""Question 1 - data preparation, leakage and experimental design (UNSW-NB15).

Run from the project root:  python src/q1.py
Writes results/tables/q1_*, results/figures/q1_*, results/splits/*, results/q1_summary.json.
The TEST split is built here (sizes reported) but no model is ever evaluated on it in Q1.
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_selection import SelectKBest, f_classif  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import (ShuffleSplit, StratifiedGroupKFold, StratifiedKFold,  # noqa: E402
                                     StratifiedShuffleSplit, cross_val_predict, train_test_split)
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import preprocess as pp  # noqa: E402
from config import CLASS_ORDER, SEED, UNSW_TARGET  # noqa: E402
from data import feature_hash, load_unsw_splits  # noqa: E402
from report_utils import PALETTE, TEXT2, plt, save_fig, save_summary, save_table  # noqa: E402

warnings.filterwarnings("ignore", message="Bins whose width are too small")
T = UNSW_TARGET
summary = {}


def class_table(frames):
    out = {}
    for name, df in frames.items():
        vc = df[T].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
        out[(name, "n")] = vc
        out[(name, "%")] = (vc / vc.sum() * 100).round(2)
    tab = pd.DataFrame(out)
    tab.loc["Total"] = [tab[c].sum() if c[1] == "n" else 100.0 for c in tab.columns]
    return tab


# ------------------------------------------------------------------ (a) dataset audit
def part_a(d):
    tf, te_f, feats, cat, num = d["train_file"], d["test_file"], d["feats"], d["cat"], d["num"]
    y_bin = tf["label"].to_numpy()
    auc_id = roc_auc_score(y_bin, tf["id"])
    auc_sttl = roc_auc_score(y_bin, tf["sttl"])
    dup_rows = tf.duplicated(subset=feats + [T]).sum()
    conflict_rows = int((d["pool"].groupby("grp")[T].transform("nunique") > 1).sum())
    skew = tf[num].skew()
    overlap = len(te_f.drop_duplicates(subset=feats + [T])) - len(d["test"])
    rows = [
        ("Domain / target", "Network flows, UNSW Canberra Cyber Range (2015); target attack_cat, 10 classes", "Multiclass, imbalanced"),
        ("Raw size", f"{len(tf):,} (training file) + {len(te_f):,} (test file); file names swapped", "Files assigned by row count"),
        ("Features", f"{len(cat)} categorical (proto {tf.proto.nunique()}, service {tf.service.nunique()}, state {tf.state.nunique()} levels), {len(num)} numeric", "Encoding + scaling needed"),
        ("Missing values", f"0 NaN cells; service = '-' in {(tf.service == '-').mean():.1%} of rows", "'-' kept as its own category"),
        ("Exact duplicates", f"{dup_rows:,} rows ({dup_rows / len(tf):.1%}); Generic {int((tf[T]=='Generic').sum()):,} -> {int((d['pool'][T]=='Generic').sum()):,} after dedup", "Dedup before splitting"),
        ("Conflicting labels", f"{conflict_rows:,} deduplicated rows share a feature vector with another class", "Group-aware splits; irreducible error"),
        ("Train/test overlap", f"{overlap:,} deduplicated test rows have a feature vector seen in training", "Removed from TEST"),
        ("Unseen categories", "state ACC, CLO occur only in the test file", "handle_unknown='infrequent_if_exist'"),
        ("Anomalous values", f"no negatives; max skew {skew.max():.0f} ({skew.idxmax()}); sbytes median {tf.sbytes.median():.0f}, max {tf.sbytes.max():,}", "log1p before scaling (non-tree models)"),
        ("Near-constant", ", ".join(c for c in num if tf[c].nunique() <= 2), "Kept; little information"),
        ("Problematic predictor: id", f"row number, file sorted by class; AUC {auc_id:.3f} for attack vs normal", "Dropped (order leak)"),
        ("Problematic predictor: sttl", f"AUC {auc_sttl:.3f} alone (testbed TTL artefact)", "Kept; discussed as shortcut"),
    ]
    audit = pd.DataFrame(rows, columns=["Check", "Finding", "Consequence"]).set_index("Check")
    save_table(audit, "q1_audit", "UNSW-NB15 dataset audit (computed by src/q1.py).")
    classes = class_table({"Raw train file": tf, "Dedup pool": d["pool"], "TRAIN": d["train"],
                           "VALIDATION": d["val"], "TEST": d["test"]})
    save_table(classes, "q1_class_distribution", "Class counts and shares per stage (exact partition sizes).", float_format="%.2f")
    summary["sizes"] = {k: len(d[k]) for k in ["train_file", "test_file", "pool", "sub", "train", "val", "test"]}
    sttl_top = {("attack" if k else "normal"): tf.loc[tf["label"] == k, "sttl"].value_counts(normalize=True).head(2).round(3).to_dict()
                for k in (0, 1)}
    summary["audit_sttl_top_values"] = {k: {int(a): float(b) for a, b in v.items()} for k, v in sttl_top.items()}
    summary["audit_is_sm_ips_ports_share_1"] = float(tf["is_sm_ips_ports"].mean())
    summary["audit"] = {"auc_id": auc_id, "auc_sttl": auc_sttl, "dup_rows": int(dup_rows),
                        "conflict_rows": conflict_rows, "test_overlap_removed": int(overlap)}
    print("[a] sizes:", summary["sizes"])


# ------------------------------------------------------------------ (b) stratified vs random
def part_b(d, n_seeds=200):
    sub = d["sub"]
    y, g = sub[T].to_numpy(), sub["grp"].to_numpy()
    pool_share = pd.Series(y).value_counts(normalize=True).reindex(CLASS_ORDER)
    records = []
    t0 = time.perf_counter()
    for seed in range(n_seeds):
        splits = {
            "Random": next(ShuffleSplit(1, test_size=0.2, random_state=seed).split(sub))[1],
            "Stratified": next(StratifiedShuffleSplit(1, test_size=0.2, random_state=seed).split(sub, y))[1],
            "Stratified + group": next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(sub, y, g))[1],
        }
        for method, idx in splits.items():
            vc = pd.Series(y[idx]).value_counts().reindex(CLASS_ORDER).fillna(0)
            share = vc / len(idx)
            for c in CLASS_ORDER:
                records.append((seed, method, c, int(vc[c]), abs(share[c] - pool_share[c]) * 100,
                                abs(share[c] / pool_share[c] - 1) * 100))
    raw = pd.DataFrame(records, columns=["seed", "method", "class", "val_count", "abs_dev_pp", "rel_dev_pct"])
    raw.to_csv(Path(__file__).resolve().parents[1] / "results" / "tables" / "q1b_split_seeds.csv", index=False)
    agg = (raw.groupby(["class", "method"])
              .agg(mean_rel_dev=("rel_dev_pct", "mean"), p95_rel_dev=("rel_dev_pct", lambda s: s.quantile(.95)),
                   max_abs_dev_pp=("abs_dev_pp", "max"), min_val_count=("val_count", "min"))
              .unstack("method").reindex(CLASS_ORDER))
    save_table(agg.round(2), "q1b_split_deviation",
               f"Validation class-share deviation from the 40k pool over {n_seeds} seeds (relative deviation in %, absolute in percentage points).",
               float_format="%.2f")
    worms = raw[raw["class"] == "Worms"].groupby("method")["val_count"]
    summary["q1b"] = {"seeds": n_seeds, "pool_worms": int((sub[T] == "Worms").sum()),
                      "worms_val_count_range": {m: [int(s.min()), int(s.max())] for m, s in worms},
                      "worms_val_le3_share": {m: float((s <= 3).mean()) for m, s in worms},
                      "seconds": round(time.perf_counter() - t0, 1)}

    plot_b(agg, pool_share, len(sub), n_seeds)
    print("[b] Worms val count range:", summary["q1b"]["worms_val_count_range"])


def plot_b(agg, pool_share, n_pool, n_seeds):
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ypos = np.arange(len(CLASS_ORDER))
    for i, m in enumerate(["Random", "Stratified", "Stratified + group"]):
        v = agg[("p95_rel_dev", m)].to_numpy()
        ax.scatter(v, ypos + (i - 1) * 0.22, s=36, color=PALETTE[i], label=m, zorder=3,
                   edgecolor="white", linewidth=1)
    ax.set_yticks(ypos, [f"{c} ({int(round(pool_share[c] * n_pool)):,})" for c in CLASS_ORDER])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("95th percentile of |relative deviation| of the validation class share (%, log scale)")
    ax.set_title(f"Class-share deviation of an 80/20 split over {n_seeds} seeds", loc="left", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, fontsize=8)
    save_fig(fig, "q1b_split_deviation")


def replot_b(d):
    """Redraw the Q1b figure from the saved per-seed CSV (no 15-minute recomputation)."""
    raw = pd.read_csv(Path(__file__).resolve().parents[1] / "results" / "tables" / "q1b_split_seeds.csv")
    agg = (raw.groupby(["class", "method"])
              .agg(p95_rel_dev=("rel_dev_pct", lambda s: s.quantile(.95))).unstack("method").reindex(CLASS_ORDER))
    pool_share = d["sub"][T].value_counts(normalize=True).reindex(CLASS_ORDER)
    plot_b(agg, pool_share, len(d["sub"]), raw["seed"].nunique())


# ------------------------------------------------------------------ (c) preprocessing pipeline
def part_c(d):
    X = d["train"][d["feats"]]
    sc = pp.scaled(d["cat"], d["num"]).fit(X)
    tr = pp.tree(d["cat"], d["num"]).fit(X)
    nb = pp.catnb(d["cat"], d["num"]).fit(X)
    oh = sc.named_transformers_["cat"]
    unseen = d["test_file"][d["test_file"]["state"].isin(["ACC", "CLO"])][d["feats"]]   # features only
    names = list(sc.get_feature_names_out())
    infreq_col = names.index("cat__state_infrequent_sklearn")
    routed = sc.transform(unseen)[:, infreq_col]
    kb = nb[0].named_transformers_["num"][1]
    rows = [
        ("LR, k-NN, GaussianNB", "one-hot (min_frequency=20, unseen -> infrequent)", "median impute, log1p, standardise",
         sc.transform(X.head(1)).shape[1], "distances / penalties / Gaussian likelihoods depend on scale and skew"),
        ("DT, RF, AdaBoost, GB", "one-hot (min_frequency=20, unseen -> infrequent)", "median impute only",
         tr.transform(X.head(1)).shape[1], "threshold splits are invariant to monotone rescaling; GB/AdaBoost reject NaN"),
        ("CategoricalNB", "ordinal codes, unseen -> reserved code 0", "10 quantile bins fitted on TRAIN",
         nb.transform(X.head(1)).shape[1], "models per-category frequencies; needs non-negative integer codes"),
    ]
    tab = pd.DataFrame(rows, columns=["Model family", "Categorical", "Numeric", "Encoded columns", "Why"]).set_index("Model family")
    save_table(tab, "q1c_preprocessing", "Leakage-safe preprocessing per model family (all fitted on TRAIN only, inside the Pipeline).")
    summary["q1c"] = {"infrequent_state_levels": [str(x) for x in oh.infrequent_categories_[2]],
                      "infrequent_proto_levels": int(len(oh.infrequent_categories_[0])),
                      "unseen_rows_routed_to_infrequent": f"{int(routed.sum())}/{len(routed)}",
                      "catnb_features_with_merged_bins": int(sum(n < 10 for n in kb.n_bins_))}
    print("[c]", summary["q1c"])


# ------------------------------------------------------------------ (d) leakage demonstration
def part_d(d):
    feats, cat, num = d["feats"], d["cat"], d["num"]
    train = d["train"]
    X, y, g = train[feats], train[T], train["grp"]
    gcv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    pcv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    res = []

    # A: duplicates. TRAIN rows are expanded with all their copies from the raw file, so both arms use the
    # SAME rows and class priors; only the CV split differs (copies kept together vs allowed to straddle folds).
    # A third column (deduplicated TRAIN) separates the evaluation-weighting effect of duplicates.
    knn = lambda: Pipeline([("pre", pp.scaled(cat, num)), ("m", KNeighborsClassifier(5, weights="distance", n_jobs=-1))])
    p_clean = cross_val_predict(knn(), X, y, cv=gcv, groups=g)
    tf = d["train_file"]
    key_tf, key_tr = feature_hash(tf, feats + [T]), set(feature_hash(train, feats + [T]))
    exp = tf[np.isin(key_tf, list(key_tr))].reset_index(drop=True)
    exp_g = feature_hash(exp, feats)
    p_grp = cross_val_predict(knn(), exp[feats], exp[T], cv=gcv, groups=exp_g)
    p_plain = cross_val_predict(knn(), exp[feats], exp[T], cv=pcv)
    f1s = lambda yt, yp: f1_score(yt, yp, labels=CLASS_ORDER, average=None, zero_division=0)
    per_class = pd.DataFrame({
        "dedup, group CV (valid)": f1s(y, p_clean),
        "with copies, group CV": f1s(exp[T], p_grp),
        "with copies, plain CV (INVALID-A)": f1s(exp[T], p_plain),
    }, index=CLASS_ORDER)
    per_class["weighting effect"] = per_class.iloc[:, 1] - per_class.iloc[:, 0]
    per_class["cross-fold leak"] = per_class.iloc[:, 2] - per_class.iloc[:, 1]
    save_table(per_class.round(3), "q1d_duplicates_per_class",
               "Per-class F1 of k-NN (5-fold CV) on TRAIN: deduplicated (valid), TRAIN plus its raw copies with copies kept "
               "in one fold, and with copies allowed to straddle folds (INVALID-A, demonstration only).")
    res.append(("A", "copies straddle CV folds (same rows and priors)", "k-NN",
                f1_score(exp[T], p_grp, average="macro"), f1_score(exp[T], p_plain, average="macro")))
    dup_share = 1 - len(train) / len(exp)

    # B: id (row number of a class-sorted file) used as a feature, RF
    rf = lambda cols: Pipeline([("pre", pp.tree(cat, cols)),
                                ("m", RandomForestClassifier(100, n_jobs=-1, random_state=SEED))])
    p0 = cross_val_predict(rf(num), X, y, cv=gcv, groups=g)
    p1 = cross_val_predict(rf(num + ["id"]), train[feats + ["id"]], y, cv=gcv, groups=g)
    res.append(("B", "id (target-derived via file order) as feature", "RF", f1_score(y, p0, average="macro"),
                f1_score(y, p1, average="macro")))

    # C: scaling + SelectKBest fitted on all rows before CV, LR
    lr = lambda: LogisticRegression(max_iter=3000)
    valid = Pipeline([("pre", pp.scaled(cat, num)), ("k", SelectKBest(f_classif, k=10)), ("m", lr())])
    pv = cross_val_predict(valid, X, y, cv=gcv, groups=g)
    X_leak = SelectKBest(f_classif, k=10).fit_transform(pp.scaled(cat, num).fit_transform(X), y)
    pl = cross_val_predict(lr(), X_leak, y, cv=gcv, groups=g)
    # why arm C shows no effect: compare the all-rows selection with the selection made inside each fold
    sel_pre = pp.scaled(cat, num).fit(X)
    names = sel_pre.get_feature_names_out()
    all_sel = set(names[SelectKBest(f_classif, k=10).fit(sel_pre.transform(X), y).get_support()])
    overlaps = []
    for a, _ in gcv.split(X, y, g):
        fp = pp.scaled(cat, num).fit(X.iloc[a])
        fs = set(fp.get_feature_names_out()[SelectKBest(f_classif, k=10).fit(fp.transform(X.iloc[a]), y.iloc[a]).get_support()])
        overlaps.append(len(fs & all_sel))
    summary["q1d_arm_c_selected_all_rows"] = sorted(all_sel)
    summary["q1d_arm_c_fold_overlap_of_10"] = overlaps
    res.append(("C", "scaler + SelectKBest(k=10) fitted on all rows", "LR", f1_score(y, pv, average="macro"),
                f1_score(y, pl, average="macro")))

    # C-control: same leak with real labels but 1,000 pure-noise features (no signal), 10 repetitions
    no_worms = train[train[T] != "Worms"]          # Worms too rare for 5-fold CV at small n
    control = {}
    for n in (500, 2000):
        reps = []
        for rep in range(10):
            s, _ = train_test_split(no_worms, train_size=n, stratify=no_worms[T], random_state=rep)
            Z = np.random.default_rng(rep).standard_normal((n, 1000))
            cv = StratifiedKFold(5, shuffle=True, random_state=rep)
            v = cross_val_predict(Pipeline([("k", SelectKBest(f_classif, k=10)), ("m", lr())]), Z, s[T], cv=cv)
            lk = cross_val_predict(lr(), SelectKBest(f_classif, k=10).fit_transform(Z, s[T]), s[T], cv=cv)
            reps.append((f1_score(s[T], v, average="macro"), f1_score(s[T], lk, average="macro")))
        a = np.array(reps)
        control[n] = {"valid_mean": a[:, 0].mean(), "invalid_mean": a[:, 1].mean(),
                      "inflation_mean": (a[:, 1] - a[:, 0]).mean(), "inflation_std": (a[:, 1] - a[:, 0]).std()}
        res.append(("C-control", f"same leak, 1,000 noise-only features, n={n} (mean of 10)", "LR",
                    a[:, 0].mean(), a[:, 1].mean()))

    tab = pd.DataFrame(res, columns=["Arm", "Invalid procedure", "Model", "Macro-F1 VALID", "Macro-F1 INVALID"])
    tab["Inflation"] = tab["Macro-F1 INVALID"] - tab["Macro-F1 VALID"]
    summary_control = control
    save_table(tab.set_index("Arm"), "q1d_leakage",
               "Controlled leakage demonstration (5-fold CV on TRAIN). INVALID procedures are deliberately wrong and used only here.")
    summary["q1d"] = {"arms": tab.round(4).to_dict(orient="records"),
                      "copies_share_in_expanded_train": float(dup_share),
                      "expanded_train_rows": int(len(exp)),
                      "noise_control": summary_control}

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ypos = np.arange(len(CLASS_ORDER))
    h = 0.27
    for i, col in enumerate(per_class.columns[:3]):
        ax.barh(ypos + (i - 1) * h, per_class[col], height=h - 0.03, color=PALETTE[i], label=col)
    ax.set_yticks(ypos, CLASS_ORDER)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 (5-fold cross-validation on TRAIN, k-NN)")
    ax.set_title("How duplicates change per-class F1 (plain-CV arm is invalid, demonstration only)",
                 loc="left", fontsize=10)
    ax.legend(loc="lower right", fontsize=7.5)
    save_fig(fig, "q1d_duplicates_per_class")
    print("[d]\n" + tab.round(4).to_string(index=False))


if __name__ == "__main__":
    import json
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="abcd", help="subset of parts to run, e.g. 'd'; 'p' redraws the part-b figure from its CSV (part b takes ~15 min)")
    args = ap.parse_args()
    prev = Path(__file__).resolve().parents[1] / "results" / "q1_summary.json"
    if prev.exists() and args.parts != "abcd":
        summary.update(json.loads(prev.read_text(encoding="utf-8")))     # keep results of parts not re-run
    t = time.perf_counter()
    data = load_unsw_splits()
    for p, fn in {"a": part_a, "b": part_b, "p": replot_b, "c": part_c, "d": part_d}.items():
        if p in args.parts:
            fn(data)
    summary[f"runtime_s_parts_{args.parts}"] = round(time.perf_counter() - t, 1)
    summary["seed"] = SEED
    save_summary("q1", summary)
    print(f"done in {round(time.perf_counter() - t, 1)} s")
