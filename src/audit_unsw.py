"""Pre-audit of UNSW-NB15 (official partitioned CSVs).

Each check answers one question a reviewer would ask before trusting any model
trained on this data. Output: printed report + CSV tables in results/audit/.
Run from the project root:  python src/audit_unsw.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "unsw" / "UNSW-NB15"
OUT = ROOT / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 463

# NOTE: in this distribution the file NAMES are swapped relative to the paper:
# the file called "testing-set" has 175,341 rows (= official training size).
# We therefore assign by row count, never by file name.
files = {p.name: pd.read_csv(p, encoding="utf-8-sig") for p in RAW.glob("*.csv")}
big = max(files, key=lambda k: len(files[k]))
small = min(files, key=lambda k: len(files[k]))
train, test = files[big], files[small]
print(f"TRAIN <- {big}: {train.shape}   TEST <- {small}: {test.shape}")

CAT = ["proto", "service", "state"]
TARGETS = ["attack_cat", "label"]
NUM = [c for c in train.columns if c not in CAT + TARGETS + ["id"]]
FEATS = CAT + NUM

# 1) Missing values: real NaN, plus placeholder tokens that *mean* missing.
print("\n[1] Missing values")
for name, df in [("train", train), ("test", test)]:
    nan_total = int(df.isna().sum().sum())
    dash = {c: int((df[c] == "-").sum()) for c in CAT}
    print(f"  {name}: NaN cells={nan_total}; '-' placeholders={dash}")

# 2) Class distribution (multiclass + binary) in both partitions.
print("\n[2] Class distribution")
dist = pd.concat(
    {"train_n": train.attack_cat.value_counts(),
     "train_%": train.attack_cat.value_counts(normalize=True).mul(100).round(2),
     "test_n": test.attack_cat.value_counts(),
     "test_%": test.attack_cat.value_counts(normalize=True).mul(100).round(2)},
    axis=1)
print(dist.to_string())
print("  binary label % attack: train",
      round(train.label.mean() * 100, 2), "| test", round(test.label.mean() * 100, 2))
dist.to_csv(OUT / "unsw_class_distribution.csv")

# 3) Duplicates: identical feature vectors (id excluded - it is just a row number).
print("\n[3] Duplicates")
for name, df in [("train", train), ("test", test)]:
    dup_rows = df.duplicated(subset=FEATS + TARGETS).sum()
    dup_feats = df.duplicated(subset=FEATS).sum()
    # same features but DIFFERENT label -> irreducible label noise
    conflict = (df.groupby(FEATS, dropna=False)["attack_cat"].nunique() > 1).sum()
    print(f"  {name}: exact duplicate rows={dup_rows} ({dup_rows/len(df):.1%}); "
          f"duplicate feature vectors={dup_feats}; feature groups with conflicting attack_cat={conflict}")
dup_by_class = (train[train.duplicated(subset=FEATS + TARGETS, keep=False)]
                .attack_cat.value_counts())
print("  train rows involved in duplication, by class:\n" + dup_by_class.to_string())

# 4) Train/test overlap: test rows whose exact feature vector also appears in train.
key = lambda df: pd.util.hash_pandas_object(df[FEATS], index=False)
overlap = key(test).isin(set(key(train)))
print(f"\n[4] Test rows with an identical feature vector in train: {overlap.sum()} ({overlap.mean():.1%})")

# 5) Categorical cardinality and unseen categories (why handle_unknown matters).
print("\n[5] Categorical features")
for c in CAT:
    tr, te = set(train[c]), set(test[c])
    print(f"  {c}: train levels={len(tr)}, test levels={len(te)}, "
          f"in test but not train={sorted(te - tr)[:10]}{'...' if len(te - tr) > 10 else ''}")
rare = train.proto.value_counts()
print(f"  proto levels with <10 rows in train: {(rare < 10).sum()}")

# 6) Numeric anomalies: negatives, constant columns, extreme skew, huge ranges.
print("\n[6] Numeric profile (train)")
prof = pd.DataFrame({
    "min": train[NUM].min(), "median": train[NUM].median(), "max": train[NUM].max(),
    "zero_%": (train[NUM] == 0).mean().mul(100).round(1),
    "n_unique": train[NUM].nunique(),
    "skew": train[NUM].skew().round(1),
})
print(prof.sort_values("skew", ascending=False).head(15).to_string())
print("  columns with negative values:", list(prof.index[prof["min"] < 0]))
print("  near-constant columns (<=2 unique):", list(prof.index[prof["n_unique"] <= 2]))
prof.to_csv(OUT / "unsw_numeric_profile.csv")

# 7) Suspicious predictors: can ONE column alone predict the label?
#    A single feature with near-perfect AUC is a red flag (shortcut / artefact).
print("\n[7] Single-feature 'shortcut' check (binary label, train)")
y = train.label.values
rows = []
for c in NUM + ["id"]:
    x = train[c].values
    auc = roc_auc_score(y, x)
    rows.append((c, max(auc, 1 - auc)))
auc_tab = pd.DataFrame(rows, columns=["feature", "AUC_single"]).sort_values("AUC_single", ascending=False)
print(auc_tab.head(10).to_string(index=False))
auc_tab.to_csv(OUT / "unsw_single_feature_auc.csv", index=False)

# depth-2 tree on sttl alone vs. on everything numeric: how much does one column explain?
stump = DecisionTreeClassifier(max_depth=2, random_state=SEED)
acc_sttl = cross_val_score(stump, train[["sttl"]], y, cv=5).mean()
print(f"  5-fold CV accuracy, depth-2 tree on 'sttl' alone: {acc_sttl:.3f} "
      f"(majority baseline {max(y.mean(), 1 - y.mean()):.3f})")

# 8) Is the file ordered by class? (matters for 'id' and for naive unshuffled splits)
first_attack = train.index[train.label == 1].min()
print(f"\n[8] Row order: first attack row index={first_attack}; "
      f"label of first/last 5 rows: {train.label.head().tolist()} / {train.label.tail().tolist()}")
