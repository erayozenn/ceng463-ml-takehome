"""Question 4 - decision trees, bagging and boosting (UNSW-NB15).

Run from the project root, in this order (the second part reads the first part's output):
    python src/q4.py boost   # AdaBoost + GradientBoosting curves (slow, ~10 min, parallel over configs)
    python src/q4.py main    # DT, RF, comparison, timing, importance, TTL ablation
    python src/q4.py checks  # report checks from saved outputs only (also run at the end of `main`)
    python src/q4.py         # all of the above, in sequence

Protocol (same as Q2): fit on TRAIN, score on VALIDATION, select by Macro-F1. The TEST split is never touched.
Tuning loops fit the tree preprocessor once on TRAIN and reuse the transformed arrays (identical to
refitting it inside every Pipeline, because it is always fitted on the same TRAIN rows). Timing and
permutation importance use the full Pipeline on raw columns.
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,  # noqa: E402
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, plot_tree  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

import preprocess as pp  # noqa: E402
from config import CLASS_ORDER, ROOT, SEED, UNSW_TARGET  # noqa: E402
from data import load_unsw_splits  # noqa: E402
from report_utils import PALETTE, TEXT, TEXT2, plt, save_fig, save_summary, save_table  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, message=".*infrequent.*")
T = UNSW_TARGET
TTL = ["sttl", "dttl", "ct_state_ttl"]
BOOST_JSON = ROOT / "results" / "q4_boost.json"
summary = {}

DT_GRID = {"criterion": ["gini", "entropy"], "max_depth": [3, 5, 8, 12, 20, None],
           "min_samples_leaf": [1, 5, 20, 50], "ccp_alpha": [0.0, 1e-4, 1e-3]}
RF_DEPTHS, RF_MAXF, RF_NS = [8, 16, None], ["sqrt", 0.3, 0.6], [25, 50, 100, 200, 400]
ADA_LR, ADA_DEPTH, ADA_N = [0.1, 0.5, 1.0], [1, 3], 400
GB_LR, GB_N, GB_DEPTH = [0.03, 0.1, 0.3], 300, 3
HGB_L2 = 1.0


def mf1(y, p):
    return f1_score(y, p, average="macro", labels=CLASS_ORDER, zero_division=0)


def prepared(d):
    """TRAIN/VALIDATION raw frames plus arrays transformed by a tree preprocessor fitted on TRAIN only."""
    Xtr, ytr, Xva, yva = d["train"][d["feats"]], d["train"][T], d["val"][d["feats"]], d["val"][T]
    pre = pp.tree(d["cat"], d["num"]).fit(Xtr)
    return Xtr, ytr.to_numpy(), Xva, yva.to_numpy(), pre.transform(Xtr), pre.transform(Xva), pre


# ------------------------------------------------------------------ (d) boosting curves (background part)
def _boost_one(kind, lr, depth, Atr, ytr, Ava, yva):
    if kind == "AdaBoost":
        est = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth, random_state=SEED),
                                 n_estimators=ADA_N, learning_rate=lr, random_state=SEED)
    else:
        est = GradientBoostingClassifier(n_estimators=GB_N, learning_rate=lr, max_depth=depth, random_state=SEED)
    t0 = time.perf_counter()
    est.fit(Atr, ytr)
    fit_s = time.perf_counter() - t0
    rows = [{"model": kind, "learning_rate": lr, "base_depth": depth, "n_estimators": i + 1,
             "train_macro_f1": mf1(ytr, ptr), "val_macro_f1": mf1(yva, pva)}
            for i, (ptr, pva) in enumerate(zip(est.staged_predict(Atr), est.staged_predict(Ava)))]
    return rows, {"model": kind, "learning_rate": lr, "base_depth": depth, "fit_s_parallel": fit_s,
                  "n_fitted": len(rows)}


def boost(d):
    _, ytr, _, yva, Atr, Ava, _ = prepared(d)
    jobs = [("GradientBoosting", lr, GB_DEPTH) for lr in GB_LR] + \
           [("AdaBoost", lr, dep) for lr in ADA_LR for dep in ADA_DEPTH]
    out = Parallel(n_jobs=len(jobs), verbose=5)(delayed(_boost_one)(k, lr, dep, Atr, ytr, Ava, yva)
                                                for k, lr, dep in jobs)
    curves = pd.DataFrame([r for rows, _ in out for r in rows])
    curves.to_csv(ROOT / "results" / "tables" / "q4_boost_curves.csv", index=False)
    best = {}
    for kind in ["AdaBoost", "GradientBoosting"]:
        r = curves[curves.model == kind].sort_values(["val_macro_f1", "n_estimators"], ascending=[False, True]).iloc[0]
        best[kind] = {"learning_rate": float(r.learning_rate), "n_estimators": int(r.n_estimators),
                      "base_depth": int(r.base_depth), "val_macro_f1": float(r.val_macro_f1)}
    BOOST_JSON.write_text(json.dumps({"best": best, "fits": [m for _, m in out]}, indent=2), encoding="utf-8")
    print(json.dumps(best, indent=2))


def plot_boost(curves, best):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3), sharey=True)
    panels = [("GradientBoosting", GB_DEPTH, "Gradient Boosting (depth-3 trees)"),
              ("AdaBoost", 1, "AdaBoost (SAMME, stumps)"), ("AdaBoost", 3, "AdaBoost (SAMME, depth-3 trees)")]
    for ax, (kind, dep, title) in zip(axes, panels):
        for i, lr in enumerate(GB_LR if kind == "GradientBoosting" else ADA_LR):
            s = curves[(curves.model == kind) & (curves.learning_rate == lr) & (curves.base_depth == dep)]
            ax.plot(s.n_estimators, s.val_macro_f1, lw=2, color=PALETTE[i], label=f"lr={lr} (VALIDATION)")
            ax.plot(s.n_estimators, s.train_macro_f1, lw=1.2, ls="--", color=PALETTE[i], alpha=0.8)
        b = best[kind]
        if b["base_depth"] == dep:
            ax.scatter([b["n_estimators"]], [b["val_macro_f1"]], s=40, color=TEXT, zorder=5, label="selected")
        ax.set_xlabel("number of estimators (boosting rounds)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.legend(fontsize=7.5, loc="lower right")
    axes[0].set_ylabel("Macro-F1 (solid VALIDATION, dashed TRAIN)")
    save_fig(fig, "q4_boosting")


# ------------------------------------------------------------------ (b) single decision tree
def tune_dt(ytr, yva, Atr, Ava):
    rows = []
    keys = list(DT_GRID)
    combos = [[]]
    for k in keys:
        combos = [c + [v] for c in combos for v in DT_GRID[k]]
    for c in combos:
        p = dict(zip(keys, c))
        est = DecisionTreeClassifier(random_state=SEED, **p).fit(Atr, ytr)
        rows.append({**p, "max_depth": "None" if p["max_depth"] is None else p["max_depth"],
                     "train_macro_f1": mf1(ytr, est.predict(Atr)), "val_macro_f1": mf1(yva, est.predict(Ava)),
                     "n_leaves": est.get_n_leaves(), "depth": est.get_depth()})
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / "results" / "tables" / "q4_dt_tuning.csv", index=False)
    r = tab.sort_values(["val_macro_f1", "n_leaves"], ascending=[False, True]).iloc[0]
    best = {"criterion": r.criterion, "max_depth": None if r.max_depth == "None" else int(r.max_depth),
            "min_samples_leaf": int(r.min_samples_leaf), "ccp_alpha": float(r.ccp_alpha)}
    # log_loss is the same Shannon-entropy split rule as "entropy" in scikit-learn: check it on the selected setting
    a = DecisionTreeClassifier(random_state=SEED, **{**best, "criterion": "entropy"}).fit(Atr, ytr)
    b = DecisionTreeClassifier(random_state=SEED, **{**best, "criterion": "log_loss"}).fit(Atr, ytr)
    summary["q4_dt_log_loss_identical_to_entropy"] = bool(np.array_equal(a.predict(Ava), b.predict(Ava))
                                                          and a.tree_.node_count == b.tree_.node_count)
    crit = tab.groupby("criterion").val_macro_f1.agg(["max", "mean"])
    summary["q4_dt_criterion"] = crit.round(4).to_dict(orient="index")
    summary["q4_dt_best"] = {**best, "val_macro_f1": float(r.val_macro_f1), "train_macro_f1": float(r.train_macro_f1),
                             "n_leaves": int(r.n_leaves)}
    return tab, best


def plot_dt(tab, best):
    bd = "None" if best["max_depth"] is None else best["max_depth"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    depth_x = lambda s: s.max_depth.map(lambda v: 30 if v == "None" else int(v))  # noqa: E731
    for i, c in enumerate(DT_GRID["criterion"]):
        s = tab[tab.criterion == c].groupby("max_depth", sort=False).val_macro_f1.max().reset_index()
        axes[0].plot(depth_x(s), s.val_macro_f1, marker="o", ms=5, lw=2, color=PALETTE[i], label=c)
    axes[0].set_title("Criterion (best over other params)", loc="left", fontsize=10)
    axes[0].set_xlabel("max_depth (30 = unlimited)")
    sel = tab[(tab.criterion == best["criterion"])]
    cur = [("max_depth", sel[(sel.min_samples_leaf == best["min_samples_leaf"]) & (sel.ccp_alpha == best["ccp_alpha"])],
            "max_depth (30 = unlimited)"),
           ("min_samples_leaf", sel[(sel.max_depth == bd) & (sel.ccp_alpha == best["ccp_alpha"])], "min_samples_leaf"),
           ("ccp_alpha", sel[(sel.max_depth == bd) & (sel.min_samples_leaf == best["min_samples_leaf"])],
            "ccp_alpha (0 plotted at 1e-5)")]
    for ax, (k, s, xl) in zip(axes[1:], cur):
        x = depth_x(s) if k == "max_depth" else (s[k].replace(0.0, 1e-5) if k == "ccp_alpha" else s[k])
        ax.plot(x, s.train_macro_f1, marker="o", ms=4, lw=1.5, ls="--", color=PALETTE[1], label="TRAIN")
        ax.plot(x, s.val_macro_f1, marker="o", ms=5, lw=2, color=PALETTE[0], label="VALIDATION")
        if k != "max_depth":
            ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_title(f"{k} (others at selected)", loc="left", fontsize=10)
    axes[0].set_ylabel("Macro-F1")
    for ax in axes:
        ax.legend(fontsize=7.5, loc="lower right")
    save_fig(fig, "q4_dt_tuning")


def small_tree(ytr, yva, Atr, Ava, names, criterion):
    """Depth-3 tree for visualisation; every root-to-leaf path is written out for interpretation."""
    est = DecisionTreeClassifier(max_depth=3, criterion=criterion, random_state=SEED).fit(Atr, ytr)
    t, classes, rows = est.tree_, list(est.classes_), []
    fig, ax = plt.subplots(figsize=(15, 6))
    anns = plot_tree(est, feature_names=[n.split("__", 1)[1] for n in names], class_names=classes, node_ids=True,
                     filled=False, impurity=False, rounded=True, fontsize=8, ax=ax)
    for a in anns:   # replace the 10-number class-count vector by the majority class and its share
        txt = a.get_text()
        if "node #" not in txt:      # the "True"/"False" edge labels
            continue
        node = int(txt.split("node #", 1)[1].split("\n", 1)[0])
        counts = t.value[node][0]
        split = txt.split("\n")[1] if t.children_left[node] != -1 else "leaf"
        a.set_text(f"{split}\nn = {t.n_node_samples[node]:,}\n{classes[int(np.argmax(counts))]} "
                   f"{counts.max() / counts.sum():.0%}")
    save_fig(fig, "q4_small_tree")
    va_leaf = est.apply(Ava)

    def walk(node, conds):
        if t.children_left[node] == -1:
            counts = t.value[node][0] * t.n_node_samples[node]
            k = int(np.argmax(counts))
            m = va_leaf == node
            rows.append({"leaf": node, "path": " AND ".join(conds), "train_n": int(t.n_node_samples[node]),
                         "predicted": classes[k], "train_purity": float(counts[k] / counts.sum()),
                         "train_mix": ", ".join(f"{classes[j]} {int(round(counts[j]))}"
                                                for j in np.argsort(-counts)[:3] if counts[j] >= 0.5),
                         "val_n": int(m.sum()), "val_accuracy": float((yva[m] == classes[k]).mean()) if m.any() else np.nan})
            return
        f, thr = names[t.feature[node]].split("__", 1)[1], t.threshold[node]
        walk(t.children_left[node], conds + [f"{f} <= {thr:.4g}"])
        walk(t.children_right[node], conds + [f"{f} > {thr:.4g}"])

    walk(0, [])
    paths = pd.DataFrame(rows)
    save_table(paths.set_index("leaf"), "q4_small_tree_paths",
               "Root-to-leaf paths of the depth-3 decision tree (fit on TRAIN) with VALIDATION accuracy per leaf.")
    summary["q4_small_tree_val_macro_f1"] = mf1(yva, est.predict(Ava))
    return paths


# ------------------------------------------------------------------ (c) random forest
def _cum_curve(rf, A, y, checkpoints):
    acc, out = None, {}
    for i, tr in enumerate(rf.estimators_, start=1):
        pr = tr.predict_proba(A).astype(np.float32)
        acc = pr if acc is None else acc + pr
        if i in checkpoints:
            out[i] = mf1(y, rf.classes_[acc.argmax(axis=1)])
    return out


def tune_rf(ytr, yva, Atr, Ava):
    """One 400-tree forest per (max_depth, max_features); the first n trees give the n-tree forest."""
    rows = []
    for dep in RF_DEPTHS:
        for mf in RF_MAXF:
            t0 = time.perf_counter()
            rf = RandomForestClassifier(n_estimators=max(RF_NS), max_depth=dep, max_features=mf,
                                        random_state=SEED, n_jobs=-1).fit(Atr, ytr)
            fit_s = time.perf_counter() - t0
            ctr, cva = _cum_curve(rf, Atr, ytr, set(RF_NS)), _cum_curve(rf, Ava, yva, set(RF_NS))
            for n in RF_NS:
                rows.append({"max_depth": "None" if dep is None else dep, "max_features": str(mf), "n_estimators": n,
                             "train_macro_f1": ctr[n], "val_macro_f1": cva[n], "fit_s_400_parallel": fit_s})
            print(f"  RF depth={dep} max_features={mf}: VAL Macro-F1 @{max(RF_NS)} {cva[max(RF_NS)]:.4f}", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / "results" / "tables" / "q4_rf_tuning.csv", index=False)
    r = tab.sort_values(["val_macro_f1", "n_estimators"], ascending=[False, True]).iloc[0]
    mfv = r.max_features
    best = {"n_estimators": int(r.n_estimators), "max_depth": None if r.max_depth == "None" else int(r.max_depth),
            "max_features": mfv if mfv == "sqrt" else float(mfv)}
    summary["q4_rf_best"] = {**best, "val_macro_f1": float(r.val_macro_f1), "train_macro_f1": float(r.train_macro_f1)}
    return tab, best


def tree_correlation(ytr, yva, Atr, Ava, best):
    """Measured diversity: mean pairwise correlation of the trees' correct/incorrect vectors on VALIDATION."""
    rows = []
    for mf in ["sqrt", 0.3, 0.6, 1.0]:
        rf = RandomForestClassifier(n_estimators=100, max_depth=best["max_depth"], max_features=mf,
                                    random_state=SEED, n_jobs=-1).fit(Atr, ytr)
        probs = np.stack([t.predict_proba(Ava) for t in rf.estimators_])
        preds = rf.classes_[probs.argmax(axis=2)]
        correct = (preds == yva).astype(float)
        cor = np.corrcoef(correct)
        iu = np.triu_indices(len(correct), 1)
        agree = np.mean([(preds[i] == preds[j]).mean() for i, j in zip(*iu)][:2000])
        rows.append({"max_features": str(mf), "features_per_split": rf.estimators_[0].max_features_,
                     "mean_pairwise_corr_correctness": float(np.nanmean(cor[iu])),
                     "mean_pairwise_agreement": float(agree),
                     "mean_single_tree_val_macro_f1": float(np.mean([mf1(yva, p) for p in preds])),
                     "forest_val_macro_f1": mf1(yva, rf.classes_[probs.mean(axis=0).argmax(axis=1)])})
    tab = pd.DataFrame(rows).set_index("max_features")
    save_table(tab, "q4_tree_correlation",
               "Tree diversity vs. max\\_features (100 trees, max\\_depth as selected; VALIDATION). "
               "1.0 = plain bagging. Agreement averaged over the first 2,000 tree pairs.")
    summary["q4_tree_correlation"] = tab.round(4).to_dict(orient="index")
    return tab


def plot_rf(tab, best, corr):
    bd = "None" if best["max_depth"] is None else best["max_depth"]
    bm = str(best["max_features"])
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    s = tab[(tab.max_depth == bd) & (tab.max_features == bm)]
    axes[0].plot(s.n_estimators, s.train_macro_f1, marker="o", ms=4, ls="--", lw=1.5, color=PALETTE[1], label="TRAIN")
    axes[0].plot(s.n_estimators, s.val_macro_f1, marker="o", ms=5, lw=2, color=PALETTE[0], label="VALIDATION")
    axes[0].set_xscale("log")
    axes[0].set_xticks(RF_NS, [str(n) for n in RF_NS])
    axes[0].set_xlabel("n_estimators")
    s = tab[(tab.n_estimators == best["n_estimators"]) & (tab.max_features == bm)]
    x = s.max_depth.map(lambda v: 30 if v == "None" else int(v))
    axes[1].plot(x, s.train_macro_f1, marker="o", ms=4, ls="--", lw=1.5, color=PALETTE[1], label="TRAIN")
    axes[1].plot(x, s.val_macro_f1, marker="o", ms=5, lw=2, color=PALETTE[0], label="VALIDATION")
    axes[1].set_xlabel("max_depth (30 = unlimited)")
    s = tab[(tab.n_estimators == best["n_estimators"]) & (tab.max_depth == bd)]
    axes[2].plot(s.max_features, s.train_macro_f1, marker="o", ms=4, ls="--", lw=1.5, color=PALETTE[1], label="TRAIN")
    axes[2].plot(s.max_features, s.val_macro_f1, marker="o", ms=5, lw=2, color=PALETTE[0], label="VALIDATION")
    axes[2].set_xlabel("max_features")
    for ax, t in zip(axes[:3], ["n_estimators", "max_depth", "max_features"]):
        ax.set_title(f"{t} (others at selected)", loc="left", fontsize=10)
        ax.set_ylabel("Macro-F1")
        ax.legend(fontsize=7.5, loc="center right")
    ax = axes[3]
    ax.plot(corr.index, corr.mean_pairwise_corr_correctness, marker="o", ms=5, lw=2, color=PALETTE[2],
            label="tree-tree correlation")
    ax.set_xlabel("max_features (1.0 = bagging)")
    ax.set_ylabel("mean pairwise correlation", color=TEXT2)
    ax2 = ax.twinx()
    ax2.plot(corr.index, corr.forest_val_macro_f1, marker="s", ms=5, lw=2, color=PALETTE[0], label="forest")
    ax2.plot(corr.index, corr.mean_single_tree_val_macro_f1, marker="^", ms=5, lw=1.5, ls=":", color=PALETTE[3],
             label="single tree (mean)")
    ax2.set_ylabel("VALIDATION Macro-F1", color=TEXT2)
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    h = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(h, [x.get_label() for x in h], fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("Diversity vs. randomised features", loc="left", fontsize=10)
    fig.tight_layout()
    save_fig(fig, "q4_rf")


# ------------------------------------------------------------------ (e) comparison, timing, importance
def make(name, p, cat, num, n_jobs=1):
    pre = pp.scaled(cat, num) if name == "kNN" else pp.tree(cat, num)
    if name == "DecisionTree":
        m = DecisionTreeClassifier(random_state=SEED, **p)
    elif name == "RandomForest":
        m = RandomForestClassifier(random_state=SEED, n_jobs=n_jobs, **p)
    elif name == "AdaBoost":
        m = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=p["base_depth"], random_state=SEED),
                               n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=SEED)
    elif name == "GradientBoosting":
        m = GradientBoostingClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                       max_depth=p["base_depth"], random_state=SEED)
    elif name == "HistGB (extra)":
        # same rounds, learning rate and tree size as the selected GradientBoosting (depth 3 -> at most 8 leaves).
        # l2_regularization=1.0: with the default 0 the Newton leaf values explode on pure leaves (hessian ~ 0)
        # and the model diverges; see hgb_stability(). One value, chosen for stability, not tuned.
        m = HistGradientBoostingClassifier(max_iter=p["n_estimators"], learning_rate=p["learning_rate"],
                                           max_depth=p["base_depth"], max_leaf_nodes=2 ** p["base_depth"],
                                           l2_regularization=HGB_L2, early_stopping=False, random_state=SEED)
    elif name == "kNN":
        m = KNeighborsClassifier(n_neighbors=p["n_neighbors"], weights=p["weights"], n_jobs=n_jobs)
    else:
        raise ValueError(name)
    return Pipeline([("pre", pre), ("m", m)])


def compare(d, params):
    """Fit every finalist once on TRAIN with one thread (n_jobs=1, BLAS/OpenMP limited to 1) after a
    warm-up fit on 2,000 random TRAIN rows; inference time = median of 3 predictions of the whole VALIDATION split."""
    Xtr, ytr, Xva, yva = d["train"][d["feats"]], d["train"][T], d["val"][d["feats"]], d["val"][T]
    fitted, preds, rows, per_class = {}, {}, [], []
    warm = Xtr.sample(2000, random_state=SEED).index     # random rows: TRAIN is ordered by class
    with threadpool_limits(limits=1):
        for name, p in params.items():
            make(name, p, d["cat"], d["num"]).fit(Xtr.loc[warm], ytr.loc[warm])
            est = make(name, p, d["cat"], d["num"])
            t0 = time.perf_counter()
            est.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            est.predict(Xva)
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                pred = est.predict(Xva)
                times.append(time.perf_counter() - t0)
            fitted[name], preds[name] = est, pred
            rows.append({"model": name, "params": json.dumps(p), "val_macro_f1": mf1(yva, pred),
                         "val_accuracy": accuracy_score(yva, pred),
                         "train_macro_f1": mf1(ytr, est.predict(Xtr)), "fit_s": fit_s,
                         "predict_s_val": float(np.median(times)),
                         "predict_ms_per_1k": 1000 * float(np.median(times)) / len(Xva) * 1000})
            print(f"  {name:18s} VAL Macro-F1 {rows[-1]['val_macro_f1']:.4f}  fit {fit_s:7.1f}s", flush=True)
            P, R, F, S = precision_recall_fscore_support(yva, pred, labels=CLASS_ORDER, zero_division=0)
            for c, f, s in zip(CLASS_ORDER, F, S):
                per_class.append({"model": name, "class": c, "f1": f, "support": int(s)})
    tab = pd.DataFrame(rows).set_index("model")
    save_table(tab.drop(columns="params"), "q4_compare",
               "Tuned tree models and the strongest Q2 classifier (k-NN) on VALIDATION; fit on TRAIN, one thread. "
               "HistGB is an extra speed reference with the selected GradientBoosting settings.")
    pc = pd.DataFrame(per_class).pivot(index="class", columns="model", values="f1").reindex(CLASS_ORDER)
    pc = pc[list(params)]
    pc.insert(0, "support", pd.DataFrame(per_class).groupby("class").support.first().reindex(CLASS_ORDER))
    save_table(pc, "q4_per_class_f1", "Per-class F1 on VALIDATION.")
    summary["q4_compare"] = tab.drop(columns="params").round(4).to_dict(orient="index")
    return fitted, preds, tab


def builtin_importance(est, raw_cols, cat):
    names = est.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(est.named_steps["m"].feature_importances_, index=names)

    def orig(n):
        part, rest = n.split("__", 1)
        if part == "cat":
            return next(c for c in cat if rest.startswith(c + "_"))
        return rest

    return imp.groupby(imp.index.map(orig)).sum().reindex(raw_cols).fillna(0.0)


def group_permutation(est, X, y, cols, rng, n_repeats=5):
    """Shuffle a set of columns together (same row permutation) and return the mean Macro-F1 drop."""
    base, drops = mf1(y, est.predict(X)), []
    for _ in range(n_repeats):
        Xp = X.copy()
        idx = rng.permutation(len(X))
        Xp[cols] = X[cols].to_numpy()[idx]
        drops.append(base - mf1(y, est.predict(Xp)))
    return float(np.mean(drops)), float(np.std(drops))


def importance(d, fitted, params):
    Xtr, ytr, Xva, yva = d["train"][d["feats"]], d["train"][T], d["val"][d["feats"]], d["val"][T]
    raw = list(d["feats"])
    scorer = lambda est, X, y: mf1(y, est.predict(X))  # noqa: E731
    res, out = {}, []
    for name in ["RandomForest", "GradientBoosting"]:
        est = fitted[name]
        if name == "RandomForest":
            est.named_steps["m"].set_params(n_jobs=-1)
        pi = permutation_importance(est, Xva, yva, scoring=scorer, n_repeats=5, random_state=SEED, n_jobs=1)
        bi = builtin_importance(est, raw, d["cat"])
        df = pd.DataFrame({"builtin": bi, "perm_mean": pi.importances_mean, "perm_std": pi.importances_std}, index=raw)
        df["builtin_rank"] = df.builtin.rank(ascending=False).astype(int)
        df["perm_rank"] = df.perm_mean.rank(ascending=False).astype(int)
        res[name] = df
        out.append(df.assign(model=name))
    allimp = pd.concat(out)
    allimp.to_csv(ROOT / "results" / "tables" / "q4_importance_all.csv")
    top = pd.concat({n: res[n].sort_values("perm_mean", ascending=False).head(12)[["builtin", "builtin_rank",
                                                                                  "perm_mean", "perm_std", "perm_rank"]]
                     for n in res})
    save_table(top, "q4_importance",
               "Built-in importance (impurity / MDI, summed over one-hot columns, from TRAIN) vs. permutation "
               "importance (mean Macro-F1 drop over 5 shuffles of the raw column on VALIDATION); top 12 by permutation.")
    summary["q4_rank_corr_builtin_vs_perm"] = {n: float(res[n][["builtin", "perm_mean"]].corr(method="spearman").iloc[0, 1])
                                               for n in res}

    # misleading case 1: correlated predictors share credit -> single-column permutation understates the group
    rng = np.random.default_rng(SEED)
    groups = {"TTL (sttl, dttl, ct_state_ttl)": TTL, "size (sbytes, spkts, smean)": ["sbytes", "spkts", "smean"],
              "dest. size (dbytes, dpkts, dmean)": ["dbytes", "dpkts", "dmean"]}
    grows = []
    for name in ["RandomForest", "GradientBoosting"]:
        for g, cols in groups.items():
            m, s = group_permutation(fitted[name], Xva, yva, cols, rng)
            grows.append({"model": name, "group": g, "joint_drop": m, "joint_std": s,
                          "sum_single_drops": float(res[name].loc[cols, "perm_mean"].sum()),
                          "max_abs_spearman_in_group": float(Xtr[cols].corr(method="spearman").abs()
                                                             .where(~np.eye(len(cols), dtype=bool)).max().max())})
    gtab = pd.DataFrame(grows).set_index(["model", "group"])
    save_table(gtab, "q4_group_permutation",
               "Correlated feature groups: Macro-F1 drop when the whole group is shuffled together vs. the sum of "
               "single-column drops (VALIDATION, 5 shuffles); Spearman correlation measured on TRAIN.")
    summary["q4_group_permutation"] = {f"{m} | {g}": v for (m, g), v in gtab.round(4).to_dict(orient="index").items()}

    # misleading case 2: impurity importance rewards a high-cardinality column with no signal
    rng2 = np.random.default_rng(SEED)
    tr2, va2 = d["train"].copy(), d["val"].copy()
    tr2["random_noise"], va2["random_noise"] = rng2.normal(size=len(tr2)), rng2.normal(size=len(va2))
    num2 = d["num"] + ["random_noise"]
    est = make("RandomForest", params["RandomForest"], d["cat"], num2, n_jobs=-1).fit(tr2[d["cat"] + num2], tr2[T])
    bi = builtin_importance(est, d["cat"] + num2, d["cat"])
    pi = permutation_importance(est, va2[d["cat"] + num2], va2[T], scoring=scorer, n_repeats=5, random_state=SEED)
    pi = pd.Series(pi.importances_mean, index=d["cat"] + num2)
    summary["q4_random_noise_column"] = {
        "builtin_share": float(bi["random_noise"]), "builtin_rank": int(bi.rank(ascending=False)["random_noise"]),
        "n_features": len(bi), "perm_drop": float(pi["random_noise"]),
        "perm_rank": int(pi.rank(ascending=False)["random_noise"]),
        "builtin_share_of_binary_flags": {c: float(bi[c]) for c in ["is_sm_ips_ports", "ct_flw_http_mthd"] if c in bi}}
    return res, gtab


def plot_importance(res):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (name, df) in zip(axes, res.items()):
        top = df.sort_values("perm_mean", ascending=False).head(15).iloc[::-1]
        y = np.arange(len(top))
        bi = top.builtin / df.builtin.max()
        pm = top.perm_mean / df.perm_mean.max()
        ax.barh(y + 0.2, bi, height=0.38, color=PALETTE[1], label="built-in (MDI, TRAIN)")
        ax.barh(y - 0.2, pm, height=0.38, color=PALETTE[0], label="permutation (VALIDATION)")
        ax.set_yticks(y, top.index, fontsize=8)
        ax.set_xlabel("importance, scaled to the model's largest value")
        ax.set_title(name, loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save_fig(fig, "q4_importance")


def hgb_stability(ytr, yva, Atr, Ava, p):
    """HistGB with the selected GB settings, l2_regularization 0 (default) vs HGB_L2: score per round and
    the largest raw decision value (a diverging model has huge raw scores)."""
    out = {}
    for l2 in [0.0, HGB_L2]:
        m = HistGradientBoostingClassifier(max_iter=p["n_estimators"], learning_rate=p["learning_rate"],
                                           max_depth=p["base_depth"], max_leaf_nodes=2 ** p["base_depth"],
                                           l2_regularization=l2, early_stopping=False, random_state=SEED).fit(Atr, ytr)
        st = [mf1(yva, s) for s in m.staged_predict(Ava)]
        out[f"l2={l2}"] = {"val_macro_f1_final": st[-1], "val_macro_f1_best": max(st),
                           "best_round": int(np.argmax(st)) + 1, "max_abs_raw_score": float(np.abs(m._raw_predict(Ava)).max())}
    summary["q4_hgb_stability"] = out


def ttl_ablation(d, params, tree_name, base):
    """Refit the best tree ensemble and k-NN without the three TTL columns (threat-to-validity check)."""
    Xtr, ytr, Xva, yva = d["train"], d["train"][T], d["val"], d["val"][T]
    num = [c for c in d["num"] if c not in TTL]
    rows, pcs = [], []
    for name in [tree_name, "kNN"]:
        est = make(name, params[name], d["cat"], num, n_jobs=-1).fit(Xtr[d["cat"] + num], ytr)
        pred = est.predict(Xva[d["cat"] + num])
        rows.append({"model": name, "val_macro_f1_with_ttl": base.loc[name, "val_macro_f1"],
                     "val_macro_f1_without_ttl": mf1(yva, pred),
                     "val_accuracy_with_ttl": base.loc[name, "val_accuracy"],
                     "val_accuracy_without_ttl": accuracy_score(yva, pred)})
        F = precision_recall_fscore_support(yva, pred, labels=CLASS_ORDER, zero_division=0)[2]
        pcs.append(pd.Series(F, index=CLASS_ORDER, name=name))
    tab = pd.DataFrame(rows).set_index("model")
    tab["delta_macro_f1"] = tab.val_macro_f1_without_ttl - tab.val_macro_f1_with_ttl
    save_table(tab, "q4_ttl_ablation", "Effect of removing sttl, dttl and ct\\_state\\_ttl (VALIDATION; same tuned "
                                       "hyperparameters, refit on TRAIN).")
    pc = pd.concat(pcs, axis=1)
    summary["q4_ttl_ablation"] = tab.round(4).to_dict(orient="index")
    summary["q4_ttl_ablation_per_class_f1_without"] = pc.round(4).to_dict()
    return tab, pc


def checks(d, summ):
    """Report checks computed from saved outputs (no refitting): Macro-F1 without the 9-flow Worms class, and
    the highest TRAIN Macro-F1 any classifier can reach when identical feature vectors carry different labels."""
    pc = pd.read_csv(ROOT / "results" / "tables" / "q4_per_class_f1.csv", index_col=0)
    summ["q4_macro_f1_without_worms"] = pc.drop(index="Worms").drop(columns="support").mean().round(4).to_dict()
    tr = d["train"]
    majority = tr.groupby("grp")[T].agg(lambda s: s.value_counts().index[0])
    pred = tr["grp"].map(majority)
    summ["q4_train_upper_bound"] = {"macro_f1": mf1(tr[T], pred), "accuracy": float((pred == tr[T]).mean())}
    summ["q4_generic_train_service_dns_share"] = float((tr.loc[tr[T] == "Generic", "service"] == "dns").mean())
    c = pd.read_csv(ROOT / "results" / "tables" / "q4_boost_curves.csv")
    ada = c[(c.model == "AdaBoost") & (c.base_depth == 3)]
    summ["q4_ada3_share_rounds_train_above_val"] = float((ada.train_macro_f1 > ada.val_macro_f1).mean())
    summ["q4_ada3_max_train_minus_val"] = float((ada.train_macro_f1 - ada.val_macro_f1).max())
    return summ


def main(d):
    if not BOOST_JSON.exists():
        sys.exit("run `python src/q4.py boost` first")
    boost_res = json.loads(BOOST_JSON.read_text(encoding="utf-8"))
    curves = pd.read_csv(ROOT / "results" / "tables" / "q4_boost_curves.csv")
    plot_boost(curves, boost_res["best"])
    summary["q4_boost_best"] = boost_res["best"]
    summary["q4_boost_fits"] = boost_res["fits"]

    Xtr, ytr, Xva, yva, Atr, Ava, pre = prepared(d)
    names = list(pre.get_feature_names_out())
    summary["q4_n_columns_after_onehot"] = len(names)
    print("Decision tree grid ...", flush=True)
    dt_tab, dt_best = tune_dt(ytr, yva, Atr, Ava)
    plot_dt(dt_tab, dt_best)
    small_tree(ytr, yva, Atr, Ava, names, dt_best["criterion"])
    print("Random forest grid ...", flush=True)
    rf_tab, rf_best = tune_rf(ytr, yva, Atr, Ava)
    corr = tree_correlation(ytr, yva, Atr, Ava, rf_best)
    plot_rf(rf_tab, rf_best, corr)

    knn = json.loads((ROOT / "results" / "q2_best.json").read_text(encoding="utf-8"))["kNN"]
    strip = lambda b: {k: v for k, v in b.items() if k != "val_macro_f1"}  # noqa: E731
    params = {"DecisionTree": dt_best, "RandomForest": rf_best,
              "AdaBoost": strip(boost_res["best"]["AdaBoost"]),
              "GradientBoosting": strip(boost_res["best"]["GradientBoosting"]),
              "HistGB (extra)": strip(boost_res["best"]["GradientBoosting"]), "kNN": knn}
    hgb_stability(ytr, yva, Atr, Ava, params["GradientBoosting"])
    print("Final comparison (one thread, timed) ...", flush=True)
    fitted, preds, cmp = compare(d, params)
    print("Importance ...", flush=True)
    res, _ = importance(d, fitted, params)
    plot_importance(res)
    ens = cmp.loc[["RandomForest", "AdaBoost", "GradientBoosting"], "val_macro_f1"].idxmax()
    print(f"TTL ablation ({ens} + kNN) ...", flush=True)
    ttl_ablation(d, params, ens, cmp)
    best_out = {k: v for k, v in params.items() if k != "HistGB (extra)"}
    best_out["best_tree_ensemble"] = ens
    (ROOT / "results" / "q4_best.json").write_text(json.dumps(best_out, indent=2), encoding="utf-8")
    return cmp


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter()
    data = load_unsw_splits()
    if part in ("boost", "all"):
        boost(data)
    if part in ("main", "all"):
        cmp = main(data)
        summary["runtime_main_s"] = round(time.perf_counter() - t0, 1)
        summary["seed"] = SEED
        save_summary("q4", summary)
        print(cmp.drop(columns="params").round(4).to_string())
    if part in ("main", "all", "checks"):
        path = ROOT / "results" / "q4_summary.json"
        save_summary("q4", checks(data, json.loads(path.read_text(encoding="utf-8"))))
    print(f"done in {time.perf_counter() - t0:.1f} s")
