"""UNSW-NB15 loading, cleaning and the fixed TRAIN / VALIDATION / TEST partition.

Every question uses `load_unsw_splits()`, so all experiments share exactly the same rows.
Order of operations (decided in docs/plan.md, verified 2026-11-28):
  1. assign files by row count (names are swapped in the distributed archive)
  2. exact dedup on features + label
  3. group id = hash of the feature vector (identical vectors never straddle a split)
  4. stratified, group-aware subsample (~40k) -> stratified, group-aware 80/20 TRAIN / VALIDATION
  5. TEST = deduplicated official test file minus feature vectors that occur in the training file
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import (SEED, SPLITS, UNSW_CAT, UNSW_DIR, UNSW_DROP, UNSW_REDUNDANT, UNSW_SUBSAMPLE_FOLDS,
                    UNSW_TARGET, UNSW_VAL_FOLDS)


def load_unsw_raw():
    """Return (train_file, test_file) as DataFrames, assigned by row count, not by file name."""
    frames = [pd.read_csv(p, encoding="utf-8-sig") for p in sorted(UNSW_DIR.glob("*.csv"))]
    frames.sort(key=len, reverse=True)
    train_file, test_file = frames
    assert len(train_file) == 175_341 and len(test_file) == 82_332, "unexpected UNSW-NB15 row counts"
    return train_file, test_file


def unsw_features(df: pd.DataFrame):
    """(categorical, numeric) feature names; `id` and `label` are never features."""
    num = [c for c in df.columns if c not in UNSW_CAT + UNSW_DROP + [UNSW_TARGET]]
    return list(UNSW_CAT), num


def feature_hash(df: pd.DataFrame, cols) -> np.ndarray:
    return pd.util.hash_pandas_object(df[cols], index=False).to_numpy()


@lru_cache(maxsize=1)
def load_unsw_splits():
    """Build the fixed partition. Returns a dict of DataFrames plus bookkeeping."""
    train_file, test_file = load_unsw_raw()
    cat, num_all = unsw_features(train_file)
    raw_feats = cat + num_all                       # all 42 recorded features: define duplicates and groups
    num = [c for c in num_all if c not in UNSW_REDUNDANT]
    feats = cat + num                               # model inputs (41)

    pool = train_file.drop_duplicates(subset=raw_feats + [UNSW_TARGET]).reset_index(drop=True)
    pool["grp"] = feature_hash(pool, raw_feats)

    n_splits, n_take = UNSW_SUBSAMPLE_FOLDS
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    folds = [te for _, te in sgkf.split(pool, pool[UNSW_TARGET], pool["grp"])]
    sub = pool.iloc[np.concatenate(folds[:n_take])].reset_index(drop=True)

    sgkf_v = StratifiedGroupKFold(n_splits=UNSW_VAL_FOLDS, shuffle=True, random_state=SEED)
    tr_idx, va_idx = next(sgkf_v.split(sub, sub[UNSW_TARGET], sub["grp"]))
    train, val = sub.iloc[tr_idx].reset_index(drop=True), sub.iloc[va_idx].reset_index(drop=True)
    assert not set(train["grp"]) & set(val["grp"]), "a feature-vector group straddles TRAIN/VALIDATION"

    test = test_file.drop_duplicates(subset=raw_feats + [UNSW_TARGET]).reset_index(drop=True)
    seen = set(feature_hash(train_file, raw_feats))
    test = test[~pd.Series(feature_hash(test, raw_feats)).isin(seen).to_numpy()].reset_index(drop=True)

    # persist the row ids of each split so the partition can be checked independently
    pd.Series(train["id"]).to_csv(SPLITS / "unsw_train_ids.csv", index=False)
    pd.Series(val["id"]).to_csv(SPLITS / "unsw_val_ids.csv", index=False)
    pd.Series(test["id"]).to_csv(SPLITS / "unsw_test_ids.csv", index=False)

    return {"train_file": train_file, "test_file": test_file, "pool": pool, "sub": sub,
            "train": train, "val": val, "test": test, "cat": cat, "num": num, "feats": feats,
            "raw_feats": raw_feats, "num_all": num_all}


def xy(df: pd.DataFrame, feats):
    return df[feats], df[UNSW_TARGET]
