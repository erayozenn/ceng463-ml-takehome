"""Feature importance of the selected decision tree (added after the review; VALIDATION only, TEST not read).

Uses the frozen decision tree fitted on TRAIN (cached by `python src/q5.py fit` in data/q5_models.joblib) and the
same two measures as Question 4 (e): built-in impurity importance summed over one-hot columns, and permutation
importance on VALIDATION (mean Macro-F1 drop over 5 shuffles of each raw column, seed 463).

Usage:  python src/q4_dt_importance.py   -> results/tables/q4_dt_importance.{csv,tex}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

import q4  # noqa: E402
import q5  # noqa: E402
from config import SEED, UNSW_TARGET as T  # noqa: E402
from data import load_unsw_splits  # noqa: E402
from report_utils import save_table  # noqa: E402


def main():
    d = load_unsw_splits()
    est = q5.fitted_models(d)["DecisionTree"]
    raw = list(d["feats"])
    Xva, yva = d["val"][raw], d["val"][T]
    scorer = lambda e, X, y: q4.mf1(y, e.predict(X))  # noqa: E731
    pi = permutation_importance(est, Xva, yva, scoring=scorer, n_repeats=5, random_state=SEED, n_jobs=1)
    bi = q4.builtin_importance(est, raw, d["cat"])
    df = pd.DataFrame({"builtin": bi, "perm_mean": pi.importances_mean, "perm_std": pi.importances_std}, index=raw)
    df["builtin_rank"] = df.builtin.rank(ascending=False, method="min").astype(int)
    df["perm_rank"] = df.perm_mean.rank(ascending=False, method="min").astype(int)
    df = df.sort_values("perm_mean", ascending=False)
    df.to_csv(Path(q4.ROOT) / "results" / "tables" / "q4_dt_importance_all.csv")
    save_table(df.head(10)[["builtin", "builtin_rank", "perm_mean", "perm_std", "perm_rank"]], "q4_dt_importance",
               "Selected decision tree: built-in importance (impurity, summed over one-hot columns, from TRAIN) vs. "
               "permutation importance (mean Macro-F1 drop over 5 shuffles on VALIDATION); top 10 by permutation.")
    rho = df[["builtin", "perm_mean"]].corr(method="spearman").iloc[0, 1]
    print(df.head(10).round(4).to_string())
    print(f"Spearman(builtin, permutation) = {rho:.3f}; VALIDATION Macro-F1 = {q4.mf1(yva, est.predict(Xva)):.4f}")


if __name__ == "__main__":
    main()
