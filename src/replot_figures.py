"""Redraw six figures at print size from saved outputs (added after the visual review; no TEST data).

Figures: q2_tuning, q2_confusion, q4_dt_tuning, q4_small_tree, q4_rf, q4_importance.
- q2_tuning, q4_dt_tuning, q4_rf, q4_importance: read from results/tables/*.csv and results/*_best.json.
- q2_confusion: the four tuned Question 2 models are refitted on TRAIN with the saved best settings and predict
  VALIDATION; their Macro-F1 is checked against results/tables/q2_metrics.csv before the figure is drawn.
- q4_small_tree: the depth-3 visual tree is refitted on TRAIN (seconds); it also rewrites
  results/tables/q4_small_tree_paths.* with the same content.

Usage:  python src/replot_figures.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

import q2  # noqa: E402
import q4  # noqa: E402
from config import CLASS_ORDER, ROOT, UNSW_TARGET as T  # noqa: E402
from data import load_unsw_splits  # noqa: E402

TAB = ROOT / "results" / "tables"


def _depth(v):
    return v if v == "None" else int(v)


def main():
    # Question 2 tuning curves
    tab = pd.read_csv(TAB / "q2_tuning.csv", dtype=str, keep_default_na=False)
    tab["val_macro_f1"] = tab["val_macro_f1"].astype(float)
    q2.plot_tuning(tab)

    # Question 4 tuning curves and importance
    best = json.loads((ROOT / "results" / "q4_best.json").read_text(encoding="utf-8"))
    dt = pd.read_csv(TAB / "q4_dt_tuning.csv", dtype={"max_depth": str}, keep_default_na=False)
    dt["max_depth"] = dt["max_depth"].map(_depth)
    q4.plot_dt(dt, best["DecisionTree"])
    rf = pd.read_csv(TAB / "q4_rf_tuning.csv", dtype={"max_depth": str, "max_features": str}, keep_default_na=False)
    rf["max_depth"] = rf["max_depth"].map(_depth)
    q4.plot_rf(rf, best["RandomForest"])
    imp = pd.read_csv(TAB / "q4_importance_all.csv", index_col=0)
    q4.plot_importance({m: g.drop(columns="model") for m, g in imp.groupby("model", sort=False)})

    # Refits on TRAIN: depth-3 tree and the four Question 2 candidates
    d = load_unsw_splits()
    _, ytr, _, yva, Atr, Ava, pre = q4.prepared(d)
    q4.small_tree(ytr, yva, Atr, Ava, list(pre.get_feature_names_out()), best["DecisionTree"]["criterion"])

    p2 = json.loads((ROOT / "results" / "q2_summary.json").read_text(encoding="utf-8"))["q2_best_params"]
    ref = pd.read_csv(TAB / "q2_metrics.csv", index_col=0)["macro_f1"]
    Xtr, Xva, yv = d["train"][d["feats"]], d["val"][d["feats"]], d["val"][T]
    preds = {}
    for name in ["LR", "GaussianNB", "CategoricalNB", "kNN"]:
        est = q2.make(name, p2[name], d["cat"], d["num"]).fit(Xtr, d["train"][T])
        preds[name] = est.predict(Xva)
        f1 = f1_score(yv, preds[name], average="macro", labels=CLASS_ORDER, zero_division=0)
        print(f"{name:14s} VALIDATION Macro-F1 {f1:.4f} (saved {ref[name]:.4f})")
        assert np.isclose(f1, ref[name], atol=5e-4), f"{name}: predictions differ from the saved metrics"
    q2.plot_confusions(yv, preds, ["LR", "GaussianNB", "CategoricalNB", "kNN"])
    print("redrawn: q2_tuning, q2_confusion, q4_dt_tuning, q4_small_tree, q4_rf, q4_importance")


if __name__ == "__main__":
    main()
