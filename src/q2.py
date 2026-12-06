"""Question 2 - classification algorithms and error analysis (UNSW-NB15).

Run from the project root:  python src/q2.py
Protocol (same for every candidate): fit on TRAIN, score on VALIDATION, select by Macro-F1.
Writes results/tables/q2_*, results/figures/q2_*, results/q2_summary.json, results/q2_best.json.
The TEST split is never touched.
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,  # noqa: E402
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.naive_bayes import CategoricalNB, GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import preprocess as pp  # noqa: E402
from config import CLASS_ORDER, ROOT, SEED, UNSW_TARGET  # noqa: E402
from data import load_unsw_splits  # noqa: E402
from report_utils import DISPLAY, FIG_W, PALETTE, SMALL, TEXT, TEXT2, plt, save_fig, save_summary, save_table  # noqa: E402

warnings.filterwarnings("ignore", message="Bins whose width are too small")
T = UNSW_TARGET
summary = {}
BLUES = LinearSegmentedColormap.from_list("ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])

GRIDS = {
    # grids were widened after first runs left optima on the edge (GNB 0.1, CNB alpha and bins, LR C).
    # LR now peaks inside the grid; CNB alpha can only approach its natural limit 0 (unsmoothed counts),
    # and the score changes by < 0.003 between alpha = 1e-4 and 1e-10, so that edge is a plateau.
    # GaussianNB has a single numeric parameter, so its second comparison is a controlled representation
    # choice: the same pipeline with and without the log1p step.
    "LR": {"C": [0.01, 0.1, 1, 10, 100, 1000, 10000], "class_weight": [None, "balanced"]},
    "GaussianNB": {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 0.3, 1, 3], "log": [True, False]},
    "CategoricalNB": {"alpha": [1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 0.01, 0.1, 1, 10], "n_bins": [20, 80, 160, 320]},
    "kNN": {"n_neighbors": [1, 3, 5, 11, 21, 41], "weights": ["uniform", "distance"]},
}
CNB_MIN_CATEGORIES = 200     # > any code (proto has 133 levels); unseen codes get only smoothed mass


def make(model, p, cat, num):
    if model == "Dummy":
        return Pipeline([("pre", pp.tree(cat, num)), ("m", DummyClassifier(strategy="most_frequent"))])
    if model == "LR":
        return Pipeline([("pre", pp.scaled(cat, num)),
                         ("m", LogisticRegression(C=p["C"], class_weight=p["class_weight"], max_iter=5000))])
    if model == "GaussianNB":
        return Pipeline([("pre", pp.scaled(cat, num, log=p.get("log", True))),
                         ("m", GaussianNB(var_smoothing=p["var_smoothing"]))])
    if model == "CategoricalNB":
        return Pipeline([("pre", pp.catnb(cat, num, n_bins=p["n_bins"])),
                         ("m", CategoricalNB(alpha=p["alpha"], min_categories=max(CNB_MIN_CATEGORIES, p["n_bins"] + 2)))])
    if model == "kNN":
        return Pipeline([("pre", pp.scaled(cat, num)),
                         ("m", KNeighborsClassifier(n_neighbors=p["n_neighbors"], weights=p["weights"], n_jobs=-1))])
    raise ValueError(model)


def grid(model):
    keys = list(GRIDS[model])
    combos = [[]]
    for k in keys:
        combos = [c + [v] for c in combos for v in GRIDS[model][k]]
    return [dict(zip(keys, c)) for c in combos]


def label(model, p):
    return f"{model}(" + ", ".join(f"{k}={v}" for k, v in p.items()) + ")" if p else model


# ------------------------------------------------------------------ (a, b) training and tuning
def tune(d):
    Xtr, ytr, Xva, yva = d["train"][d["feats"]], d["train"][T], d["val"][d["feats"]], d["val"][T]
    rows = []
    for model in GRIDS:
        for p in grid(model):
            est = make(model, p, d["cat"], d["num"])
            t0 = time.perf_counter()
            est.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            pred = est.predict(Xva)
            rows.append({"model": model, **{k: str(v) for k, v in p.items()},
                         "params": json.dumps(p), "val_macro_f1": f1_score(yva, pred, average="macro"),
                         "val_accuracy": accuracy_score(yva, pred), "fit_s": fit_s})
            print(f"  {label(model, p):55s} Macro-F1 {rows[-1]['val_macro_f1']:.4f}", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / "results" / "tables" / "q2_tuning.csv", index=False)
    best = {}
    for model in GRIDS:
        r = tab[tab.model == model].sort_values("val_macro_f1", ascending=False).iloc[0]
        best[model] = json.loads(r["params"])
    nb_family = "GaussianNB" if (tab[tab.model == "GaussianNB"].val_macro_f1.max()
                                 >= tab[tab.model == "CategoricalNB"].val_macro_f1.max()) else "CategoricalNB"
    summary["q2_best_params"] = best
    summary["q2_nb_representation_winner"] = nb_family
    return tab, best, nb_family


def plot_tuning(tab):
    """2 x 2 panels at text width; printed text 7-8 pt."""
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.3), sharey=True)
        axes = axes.ravel()
        line = dict(marker="o", ms=3, lw=1.2)
        lr = tab[tab.model == "LR"]
        for i, cw in enumerate(["None", "balanced"]):
            s = lr[lr.class_weight == cw]
            axes[0].plot(s.C.astype(float), s.val_macro_f1, color=PALETTE[i], label=f"class_weight={cw}", **line)
        axes[0].set_xscale("log")
        axes[0].set_xlabel("C (inverse regularisation)")
        axes[0].set_title("Logistic regression", loc="left")
        g = tab[tab.model == "GaussianNB"]
        for i, (lg, lab) in enumerate([("True", "log1p + standardised"), ("False", "standardised only")]):
            s = g[g["log"] == lg]
            axes[1].plot(s.var_smoothing.astype(float), s.val_macro_f1, color=PALETTE[i], label=lab, **line)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("var_smoothing")
        axes[1].set_title("Gaussian NB", loc="left")
        c = tab[tab.model == "CategoricalNB"]
        for i, nb in enumerate(["20", "80", "160", "320"]):
            s = c[c.n_bins == nb]
            axes[2].plot(s.alpha.astype(float), s.val_macro_f1, color=PALETTE[i], label=f"{nb} bins", **line)
        axes[2].set_xscale("log")
        axes[2].set_xlabel("alpha (Laplace smoothing)")
        axes[2].set_title("Categorical NB", loc="left")
        k = tab[tab.model == "kNN"]
        for i, w in enumerate(["uniform", "distance"]):
            s = k[k.weights == w]
            axes[3].plot(s.n_neighbors.astype(int), s.val_macro_f1, color=PALETTE[i], label=w, **line)
        axes[3].set_xscale("log")
        axes[3].set_xticks([1, 3, 5, 11, 21, 41], ["1", "3", "5", "11", "21", "41"])
        axes[3].set_xlabel("k (neighbours)")
        axes[3].set_title("k-NN", loc="left")
        for ax in (axes[0], axes[2]):
            ax.set_ylabel("VALIDATION Macro-F1")
        for ax in axes:
            ax.legend(loc="upper left" if ax is axes[1] else "lower center")
        fig.tight_layout()
        save_fig(fig, "q2_tuning")


# ------------------------------------------------------------------ (c) metrics of the tuned candidates
def evaluate(d, best, nb_family):
    Xtr, ytr, Xva, yva = d["train"][d["feats"]], d["train"][T], d["val"][d["feats"]], d["val"][T]
    finalists = {"Dummy": ("Dummy", {}), "LR": ("LR", best["LR"]), "GaussianNB": ("GaussianNB", best["GaussianNB"]),
                 "CategoricalNB": ("CategoricalNB", best["CategoricalNB"]), "kNN": ("kNN", best["kNN"])}
    fitted, preds, probas, rows, per_class = {}, {}, {}, [], []
    y_attack = (yva != "Normal").astype(int).to_numpy()
    for name, (model, p) in finalists.items():
        est = make(model, p, d["cat"], d["num"]).fit(Xtr, ytr)
        pred, proba = est.predict(Xva), est.predict_proba(Xva)
        classes = list(est.classes_)
        fitted[name], preds[name], probas[name] = est, pred, (classes, proba)
        score_attack = 1 - proba[:, classes.index("Normal")]
        summary.setdefault("q2_share_val_rows_with_proba_1", {})[name] = float((proba.max(axis=1) == 1).mean())
        rows.append({"model": name, "params": json.dumps(p),
                     "accuracy": accuracy_score(yva, pred),
                     "balanced_accuracy": balanced_accuracy_score(yva, pred),
                     "macro_f1": f1_score(yva, pred, average="macro", labels=CLASS_ORDER, zero_division=0),
                     "weighted_f1": f1_score(yva, pred, average="weighted", labels=CLASS_ORDER, zero_division=0),
                     "roc_auc_ovo_macro": roc_auc_score(yva, proba, multi_class="ovo", average="macro", labels=classes),
                     "roc_auc_ovr_macro": roc_auc_score(yva, proba, multi_class="ovr", average="macro", labels=classes),
                     "roc_auc_ovr_weighted": roc_auc_score(yva, proba, multi_class="ovr", average="weighted", labels=classes),
                     "binary_roc_auc": roc_auc_score(y_attack, score_attack),
                     "binary_pr_auc": average_precision_score(y_attack, score_attack)})
        P, R, F, S = precision_recall_fscore_support(yva, pred, labels=CLASS_ORDER, zero_division=0)
        for c, a, b, f, s in zip(CLASS_ORDER, P, R, F, S):
            per_class.append({"model": name, "class": c, "precision": a, "recall": b, "f1": f, "support": int(s)})
    metrics = pd.DataFrame(rows).set_index("model")
    save_table(metrics.drop(columns="params"), "q2_metrics",
               "VALIDATION metrics of the tuned candidates (fit on TRAIN). Binary scores use 1 - P(Normal) for attack vs. normal.")
    pc = pd.DataFrame(per_class)
    pc.to_csv(ROOT / "results" / "tables" / "q2_per_class_long.csv", index=False)
    wide = pc.pivot(index="class", columns="model", values=["precision", "recall", "f1"]).reindex(CLASS_ORDER)
    wide = wide.reindex(columns=["LR", "GaussianNB", "CategoricalNB", "kNN"], level=1)
    wide.insert(0, ("support", ""), pc[pc.model == "LR"].set_index("class").support.reindex(CLASS_ORDER))
    save_table(wide.round(3), "q2_per_class", "Per-class precision, recall and F1 on VALIDATION.")
    summary["q2_metrics"] = metrics.drop(columns="params").round(4).to_dict(orient="index")
    return fitted, preds, probas, metrics


def plot_confusions(yva, preds, names):
    """One panel per model (2 x 2 at text width); the Dummy model is described in the caption instead."""
    names = [n for n in names if n != "Dummy"]
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 6.4))
        for idx, (ax, name) in enumerate(zip(axes.ravel(), names)):
            cm = confusion_matrix(yva, preds[name], labels=CLASS_ORDER)
            rn = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(rn, cmap=BLUES, vmin=0, vmax=1)
            for i in range(10):
                for j in range(10):
                    if cm[i, j]:
                        ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=5.5,
                                color="white" if rn[i, j] > 0.55 else TEXT)
            row, col = divmod(idx, 2)
            ax.set_xticks(range(10), CLASS_ORDER if row == 1 else [""] * 10, rotation=60, ha="right")
            ax.set_yticks(range(10), CLASS_ORDER if col == 0 else [""] * 10)
            if row == 1:
                ax.set_xlabel("Predicted")
            if col == 0:
                ax.set_ylabel("True")
            ax.grid(False)
            ax.set_title(DISPLAY.get(name, name), loc="left")
        fig.tight_layout()
        save_fig(fig, "q2_confusion")


def thresholds(yva, probas, names):
    y_attack = (yva != "Normal").astype(int).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    rows = []
    for i, name in enumerate(names):
        classes, proba = probas[name]
        s = 1 - proba[:, classes.index("Normal")]
        fpr, tpr, thr = roc_curve(y_attack, s)
        prec, rec, _ = precision_recall_curve(y_attack, s)
        axes[0].plot(fpr, tpr, lw=2, color=PALETTE[i], label=name)
        axes[1].plot(rec, prec, lw=2, color=PALETTE[i], label=name)
        for target in (0.90, 0.95, 0.99):
            k = int(np.argmax(tpr >= target))
            rows.append({"model": name, "target_attack_recall": target, "threshold": float(thr[k]),
                         "attack_recall": float(tpr[k]), "false_alarm_rate": float(fpr[k])})
        pred_default = (s >= 0.5).astype(int)
        rows.append({"model": name, "target_attack_recall": "default 0.5", "threshold": 0.5,
                     "attack_recall": float((pred_default[y_attack == 1]).mean()),
                     "false_alarm_rate": float((pred_default[y_attack == 0]).mean())})
    axes[0].plot([0, 1], [0, 1], ls="--", lw=1, color="#bbbbbb")
    axes[0].set_xlabel("False alarm rate (normal flows flagged)")
    axes[0].set_ylabel("Attack recall")
    axes[0].set_title("ROC, attack vs. normal (score = 1 - P(Normal))", loc="left", fontsize=10)
    axes[1].set_xlabel("Attack recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall, attack vs. normal", loc="left", fontsize=10)
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "lower left")
    save_fig(fig, "q2_roc_pr")
    tab = pd.DataFrame(rows).set_index(["model", "target_attack_recall"])
    save_table(tab.round(4), "q2_thresholds",
               "Attack-vs-normal operating points on VALIDATION: threshold needed for a target attack recall and the resulting false-alarm rate.")
    summary["q2_thresholds"] = {f"{m}|{t}": v for (m, t), v in tab["false_alarm_rate"].round(4).items()}


# ------------------------------------------------------------------ (d) class imbalance
def oversample(X, y, rng):
    """Random oversampling of every class to the size of the largest class (TRAIN only)."""
    counts = y.value_counts()
    idx = np.concatenate([rng.choice(np.flatnonzero(y.to_numpy() == c), counts.max(), replace=True)
                          if n < counts.max() else np.flatnonzero(y.to_numpy() == c) for c, n in counts.items()])
    return X.iloc[idx], y.iloc[idx]


def imbalance(d, best):
    Xtr, ytr, Xva, yva = d["train"][d["feats"]], d["train"][T], d["val"][d["feats"]], d["val"][T]
    arms = {}
    lr_p = dict(best["LR"])
    for cw in (None, "balanced"):
        p = {**lr_p, "class_weight": cw}
        arms[f"LR, class_weight={cw}"] = make("LR", p, d["cat"], d["num"]).fit(Xtr, ytr).predict(Xva)
    knn = make("kNN", best["kNN"], d["cat"], d["num"])
    arms["kNN, original TRAIN"] = knn.fit(Xtr, ytr).predict(Xva)
    Xo, yo = oversample(Xtr, ytr, np.random.default_rng(SEED))
    knn_o = make("kNN", best["kNN"], d["cat"], d["num"]).fit(Xo, yo)
    arms["kNN, TRAIN oversampled"] = knn_o.predict(Xva)
    # diagnosis: how many DISTINCT training flows sit among the k neighbours of each validation flow?
    _, ind_o = knn_o.named_steps["m"].kneighbors(knn_o.named_steps["pre"].transform(Xva))
    src = Xo.index.to_numpy()[ind_o]                       # original TRAIN row behind each (possibly copied) neighbour
    distinct = np.array([len(set(r)) for r in src])
    pred_o = arms["kNN, TRAIN oversampled"]
    summary["q2_oversampling_distinct_neighbours"] = {
        "k": int(best["kNN"]["n_neighbors"]),
        "mean_all_val": float(distinct.mean()),
        "share_single_source_all_val": float((distinct == 1).mean()),
        "share_single_source_by_pred": {c: float((distinct[pred_o == c] == 1).mean()) for c in CLASS_ORDER
                                        if (pred_o == c).any()}}
    rows, recalls = [], {}
    for name, pred in arms.items():
        P, R, F, _ = precision_recall_fscore_support(yva, pred, labels=CLASS_ORDER, zero_division=0)
        recalls[name] = R
        rows.append({"arm": name, "accuracy": accuracy_score(yva, pred), "macro_f1": f1_score(yva, pred, average="macro"),
                     "macro_recall": R.mean(), "macro_precision": P.mean(),
                     **{f"recall {c}": r for c, r in zip(CLASS_ORDER, R)}})
    tab = pd.DataFrame(rows).set_index("arm")
    save_table(tab[["accuracy", "macro_f1", "macro_precision", "macro_recall"]].round(4), "q2_imbalance",
               "Controlled class-imbalance interventions on VALIDATION (everything else fixed).")
    rec = pd.DataFrame(recalls, index=CLASS_ORDER)
    save_table(rec.round(3), "q2_imbalance_recall", "Per-class recall with and without each intervention (VALIDATION).")
    summary["q2_imbalance"] = tab.round(4).to_dict(orient="index")
    summary["q2_oversampled_train_rows"] = int(len(yo))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    ypos = np.arange(len(CLASS_ORDER))
    for ax, pair in zip(axes, [("LR, class_weight=None", "LR, class_weight=balanced"),
                               ("kNN, original TRAIN", "kNN, TRAIN oversampled")]):
        for i, name in enumerate(pair):
            ax.barh(ypos + (i - 0.5) * 0.4, rec[name], height=0.36, color=PALETTE[i], label=name)
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("Recall (VALIDATION)")
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    axes[0].set_yticks(ypos, CLASS_ORDER)
    axes[0].invert_yaxis()
    axes[0].set_title("Class weighting (LR)", loc="left", fontsize=10)
    axes[1].set_title("Training-only random oversampling (k-NN)", loc="left", fontsize=10)
    save_fig(fig, "q2_imbalance")


# ------------------------------------------------------------------ (e) error analysis
def error_analysis(d, fitted, preds, metrics, n_examples=12):
    cand = metrics.drop(index="Dummy")["macro_f1"].idxmax()
    est, pred = fitted[cand], preds[cand]
    val, train = d["val"].copy(), d["train"]
    val["pred"] = pred
    wrong = val[val[T] != val["pred"]].copy()
    # input characteristics used to explain errors
    pool = d["pool"]
    conflict_grp = set(pool.loc[pool.groupby("grp")[T].transform("nunique") > 1, "grp"])
    pre = est.named_steps["pre"]
    nn = KNeighborsClassifier(n_neighbors=5).fit(pre.transform(train[d["feats"]]), train[T])
    dist, ind = nn.kneighbors(pre.transform(wrong[d["feats"]]))
    nn_labels = train[T].to_numpy()[ind]
    wrong["nn_dist"] = dist[:, 0]
    wrong["nn_true_share"] = (nn_labels == wrong[T].to_numpy()[:, None]).mean(axis=1)
    wrong["nn_pred_share"] = (nn_labels == wrong["pred"].to_numpy()[:, None]).mean(axis=1)

    def category(r):
        if r["grp"] in conflict_grp:
            return "identical features, other label"
        if r[T] == "Normal":
            return "false alarm (Normal -> attack)"
        if r["pred"] == "Normal":
            return "missed attack (attack -> Normal)"
        low = {"Exploits", "Analysis", "Backdoor", "DoS", "Reconnaissance", "Fuzzers"}
        if r[T] in low and r["pred"] in low and r["sbytes"] < 2000:
            return "small attack flow, wrong attack type"
        return "other attack-type confusion"
    wrong["category"] = wrong.apply(category, axis=1)
    cats = wrong.groupby("category").agg(n=(T, "size"), median_sbytes=("sbytes", "median"),
                                         median_dur=("dur", "median"), share_service_dash=("service", lambda s: (s == "-").mean()),
                                         share_sttl_254=("sttl", lambda s: (s == 254).mean()),
                                         median_nn_pred_share=("nn_pred_share", "median"))
    cats["share_of_errors"] = cats["n"] / len(wrong)
    save_table(cats.sort_values("n", ascending=False).round(3), "q2_error_categories",
               f"Error categories of {cand} on VALIDATION ({len(wrong):,} misclassified flows).")
    pairs = (wrong.groupby([T, "pred"]).size().sort_values(ascending=False))
    pairs.rename("n").to_csv(ROOT / "results" / "tables" / "q2_error_pairs.csv")
    # examples: up to 2 from each of the most frequent confusion pairs, then fill
    rng = np.random.default_rng(SEED)
    picks = []
    for (t, p), _ in pairs.items():
        sub = wrong[(wrong[T] == t) & (wrong["pred"] == p)]
        picks += list(rng.choice(sub.index, min(2, len(sub)), replace=False))
        if len(picks) >= n_examples:
            break
    cols = [T, "pred", "category", "proto", "service", "state", "dur", "sbytes", "dbytes", "spkts", "sttl", "dttl",
            "ct_srv_src", "nn_dist", "nn_pred_share"]
    ex = wrong.loc[picks[:n_examples], cols].rename(columns={T: "true", "nn_pred_share": "share of 5 NN with pred label"})
    ex.insert(0, "val_id", d["val"].loc[ex.index, "id"].to_numpy())
    save_table(ex.round(3).set_index("val_id"), "q2_error_examples",
               f"{n_examples} misclassified VALIDATION flows of {cand} (5 nearest TRAIN neighbours in the model's feature space).")
    conf = wrong[wrong["category"] == "identical features, other label"]
    summary["q2_identical_category"] = {"share_sbytes_200": float((conf["sbytes"] == 200).mean()),
                                        "share_spkts_2": float((conf["spkts"] == 2).mean()),
                                        "top_protocols": conf["proto"].value_counts().head(3).to_dict(),
                                        "top_predicted": conf["pred"].value_counts().head(3).to_dict()}
    summary["q2_pairs_by_category"] = {
        "false alarms predicted Fuzzers": int(((wrong["category"] == "false alarm (Normal -> attack)") & (wrong["pred"] == "Fuzzers")).sum()),
        "missed attacks that are Fuzzers": int(((wrong["category"] == "missed attack (attack -> Normal)") & (wrong[T] == "Fuzzers")).sum())}
    # lower bound for any classifier: inside VALIDATION, rows sharing one feature vector but carrying several
    # labels can only all be right for the majority label of that vector
    vg = val.groupby("grp")[T]
    multi = vg.transform("nunique") > 1
    counts = val[multi].groupby("grp")[T].value_counts().unstack(fill_value=0)
    summary["q2_conflict_bound"] = {
        "val_rows_in_pool_conflict_groups": int(val["grp"].isin(conflict_grp).sum()),
        "val_rows_in_groups_with_several_val_labels": int(multi.sum()),
        "n_such_groups": int(len(counts)),
        "min_errors_any_classifier": int((counts.sum(axis=1) - counts.max(axis=1)).sum()),
        "candidate_errors_identical_category": int((wrong["category"] == "identical features, other label").sum())}
    other = wrong[wrong["category"] == "other attack-type confusion"]
    summary["q2_other_category"] = {"top_pairs": {f"{t} -> {q}": int(n) for (t, q), n in
                                                  other.groupby([T, "pred"]).size().sort_values(ascending=False).head(5).items()},
                                    "share_sbytes_ge_2000": float((other["sbytes"] >= 2000).mean())}
    summary["q2_sttl254_share_val_overall"] = {"Normal": float((val.loc[val[T] == "Normal", "sttl"] == 254).mean()),
                                               "attacks": float((val.loc[val[T] != "Normal", "sttl"] == 254).mean())}
    s254, err = val["sttl"] == 254, val[T] != val["pred"]
    summary["q2_error_rate_by_sttl254"] = {"error_rate_sttl_254": float(err[s254].mean()),
                                           "error_rate_other_sttl": float(err[~s254].mean()),
                                           "share_of_errors_at_254": float(s254[err].mean()),
                                           "share_of_rows_at_254": float(s254.mean())}
    right = val[val[T] == val["pred"]]
    summary["q2_sttl254_share"] = {
        "Normal correctly classified": float((right.loc[right[T] == "Normal", "sttl"] == 254).mean()),
        "Normal misclassified (false alarms)": float((wrong.loc[wrong[T] == "Normal", "sttl"] == 254).mean()),
        "attacks correctly classified": float((right.loc[right[T] != "Normal", "sttl"] == 254).mean()),
        "attacks predicted Normal (missed)": float((wrong.loc[(wrong[T] != "Normal") & (wrong["pred"] == "Normal"), "sttl"] == 254).mean())}
    summary["q2_error_analysis"] = {"candidate": cand, "n_wrong": int(len(wrong)), "n_val": int(len(val)),
                                    "categories": cats["n"].to_dict(),
                                    "top_pairs": {f"{t} -> {p}": int(n) for (t, p), n in pairs.head(8).items()}}


if __name__ == "__main__":
    t0 = time.perf_counter()
    data = load_unsw_splits()
    tab, best, nb_family = tune(data)
    plot_tuning(tab)
    fitted, preds, probas, metrics = evaluate(data, best, nb_family)
    plot_confusions(data["val"][T], preds, ["LR", "GaussianNB", "CategoricalNB", "kNN", "Dummy"])
    thresholds(data["val"][T], probas, ["LR", "GaussianNB", "CategoricalNB", "kNN"])
    imbalance(data, best)
    error_analysis(data, fitted, preds, metrics)
    best_out = {"LR": best["LR"], "NB": {"family": nb_family, **best[nb_family]}, "kNN": best["kNN"],
                "strongest_non_tree": metrics.drop(index="Dummy")["macro_f1"].idxmax()}
    (ROOT / "results" / "q2_best.json").write_text(json.dumps(best_out, indent=2), encoding="utf-8")
    summary["runtime_s"] = round(time.perf_counter() - t0, 1)
    summary["seed"] = SEED
    save_summary("q2", summary)
    print(json.dumps(best_out, indent=2))
    print(metrics.drop(columns="params").round(4).to_string())
    print(f"done in {summary['runtime_s']} s")
