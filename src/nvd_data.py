"""NVD CVE loading and the fixed temporal TRAIN / VALIDATION / TEST partition for Q3 (regression).

Target: the NVD "Primary" CVSS v3.1 base score (one consistent scorer; CNA scores are not used as a fallback).
Features may only use information that exists when a CVE is published:
  - the English description
  - the CWE given by the CVE's own CNA (weakness entry whose source == the CVE's sourceIdentifier).
    NVD-analyst CWEs (added when NVD scores the CVE) and CISA-ADP CWEs (added after publication) are excluded.
Order of operations:
  1. flatten the yearly JSON feeds 2021-2025; drop Rejected; keep rows with an NVD Primary v3.1 score;
     drop rows published after 2025
  2. global dedup by description text: keep the earliest published row (labels are not used to filter);
     CVSS scores/vectors written into a description by the CNA are masked (see CVSS_IN_TEXT)
  3. split by the `published` year: TRAIN 2021-2023, VALIDATION 2024, TEST 2025
  4. subsample (seed 463): TRAIN 24k stratified by year (proportional), VALIDATION 6k, TEST 6k
"""
import gzip
import json
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from config import RAW, ROOT, SEED, SPLITS

NVD_DIR = RAW / "nvd"
NVD_YEARS = range(2021, 2026)
NVD_SPLIT_YEARS = {"train": [2021, 2022, 2023], "val": [2024], "test": [2025]}
NVD_SIZES = {"train": 24_000, "val": 6_000, "test": 6_000}
NVD_TARGET = "score"
CACHE = ROOT / "data" / "nvd_q3.csv"

# Text-derived numeric features, fixed BEFORE any modelling (docs/plan.md, Pipeline B).
# Counts go through log1p in the pipeline; keyword flags are 0/1.
KEYWORDS = {
    "kw_remote": r"\bremote(?:ly)?\b",
    "kw_unauth": r"\bunauthenticated\b|without authentication|\bno authentication\b",
    "kw_auth": r"\bauthenticated\b|\bprivileged\b|\badmin(?:istrator)?\b",
    "kw_local": r"\blocal (?:user|attacker)s?\b|\blocally\b",
    "kw_physical": r"\bphysical\b",
    "kw_user_action": r"user interaction|\btrick(?:ing|s)?\b|\bconvinc|\bcrafted file\b|\bclick",
    "kw_dos": r"denial of service|\bcrash",
    "kw_code_exec": r"execut\w* arbitrary (?:code|commands?)|code execution|command injection",
    "kw_xss": r"cross[- ]site scripting|\bxss\b",
    "kw_sqli": r"sql injection",
    "kw_info": r"information disclosure|sensitive information|obtain information",
}
# Some CNAs (e.g. Oracle) write their own CVSS score / vector into the description. That is the label in another
# form, so the number and the vector string are removed row by row (nothing is fitted). Order matters.
CVSS_IN_TEXT = [
    r"\(?(?:CVSS:?\s?\d\.\d/)?AV:[NALP](?:/[A-Za-z]{1,3}:[A-Za-z]{1,2})+\)?",            # vectors v2, v3.x, v4.0
    r"CVSS\s*(?:v?\.?\d(?:\.\d)?)?[^.\n\d]{0,30}?(?:score|scoring)[^\d\n]{0,12}\d{1,2}(?:\.\d)?",  # "... score 4.0"
    r"CVSSv?\d?:\s*\w+\s*/\s*\d{1,2}\.\d",                                                # "CVSSv3: High / 8.1"
    r"\b(?:score|rank) of \d{1,2}(?:\.\d)?",                                             # "received a score of 4.7"
    r"CVSS\s*v?\d{1,2}\.\d\b",                                                            # "CVSS 9.1"
]
COUNTS = ["n_words", "n_digits", "n_versions"]
NUMERIC = COUNTS + list(KEYWORDS)


def _flatten(item):
    cve = item["cve"]
    if cve.get("vulnStatus") == "Rejected":
        return None
    prim = [m["cvssData"]["baseScore"] for m in cve.get("metrics", {}).get("cvssMetricV31", [])
            if m["type"] == "Primary"]
    if not prim:
        return None
    own = cve.get("sourceIdentifier")
    # CNA's own v3.1 score: kept ONLY to measure human scorer disagreement on the same rows; never a feature
    cna_score = next((m["cvssData"]["baseScore"] for m in cve.get("metrics", {}).get("cvssMetricV31", [])
                      if m["type"] == "Secondary" and m["source"] == own), np.nan)
    ws = cve.get("weaknesses", [])
    cna = [d["value"] for w in ws if w["source"] == own for d in w["description"]]
    other = [d["value"] for w in ws if w["source"] != own for d in w["description"]]
    desc = next((d["value"] for d in cve["descriptions"] if d["lang"] == "en"), "")
    return {"id": cve["id"], "published": cve["published"][:10], "description": desc, NVD_TARGET: prim[0],
            "cwe": cna[0] if cna else np.nan, "n_cwe_cna": len(set(cna)), "has_non_cna_cwe": bool(other),
            "score_cna_reference": cna_score}


def mask_cvss(desc: pd.Series):
    """Return (masked descriptions, flag of rows that contained a CVSS score or vector)."""
    out = desc.copy()
    for pat in CVSS_IN_TEXT:
        out = out.str.replace(pat, " ", regex=True, flags=re.IGNORECASE)
    return out, out != desc


def text_features(desc: pd.Series) -> pd.DataFrame:
    """Numeric features computed from the description alone (row-wise, so nothing is fitted)."""
    low = desc.str.lower()
    out = pd.DataFrame({
        "n_words": desc.str.split().str.len(),
        "n_digits": desc.str.count(r"\d"),
        "n_versions": desc.str.count(r"\b\d+(?:\.\d+)+\b"),
    }, index=desc.index)
    for name, pat in KEYWORDS.items():
        out[name] = low.str.contains(pat, regex=True).astype(int)
    return out


def build_pool():
    """All usable rows 2021-2025 after step 1 (before dedup). Cached as data/nvd_q3.csv."""
    if CACHE.exists():
        return pd.read_csv(CACHE)
    rows = []
    for y in NVD_YEARS:
        with gzip.open(NVD_DIR / f"nvdcve-2.0-{y}.json.gz") as f:
            rows += [r for r in map(_flatten, json.load(f)["vulnerabilities"]) if r]
    df = pd.DataFrame(rows)
    df["year"] = df["published"].str[:4].astype(int)
    df = df[df["year"].between(min(NVD_YEARS), max(NVD_YEARS))].reset_index(drop=True)
    df.to_csv(CACHE, index=False)
    return df


@lru_cache(maxsize=1)
def load_nvd_splits():
    pool = build_pool()
    n_raw = len(pool)
    # audit count only, on non-TEST years so TEST labels are never read
    dev = pool[pool["year"] < min(NVD_SPLIT_YEARS["test"])]
    dup_groups = dev.groupby("description")[NVD_TARGET].agg(["size", "nunique"])
    pool = pool.sort_values(["published", "id"]).drop_duplicates("description", keep="first")
    pool = pool.reset_index(drop=True)
    pool["description"], pool["cvss_in_text"] = mask_cvss(pool["description"])
    pool = pd.concat([pool, text_features(pool["description"])], axis=1)

    rng = np.random.default_rng(SEED)
    parts = {}
    for name, years in NVD_SPLIT_YEARS.items():
        block = pool[pool["year"].isin(years)]
        n = NVD_SIZES[name]
        counts = block["year"].value_counts().sort_index()
        quota = (counts / counts.sum() * n).round().astype(int)
        quota.iloc[-1] = n - quota.iloc[:-1].sum()          # make the total exact
        idx = np.concatenate([rng.choice(block.index[block["year"] == y], q, replace=False)
                              for y, q in quota.items()])
        parts[name] = pool.loc[np.sort(idx)].reset_index(drop=True)
        parts[name]["id"].to_csv(SPLITS / f"nvd_{name}_ids.csv", index=False)

    ids = [set(parts[k]["id"]) for k in parts]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "a CVE occurs in two splits"
    info = {"rows_primary_2021_2025": n_raw,
            "rows_after_dedup": len(pool),
            "duplicate_description_groups_2021_2024": int((dup_groups["size"] > 1).sum()),
            "duplicate_groups_with_conflicting_scores_2021_2024": int((dup_groups["nunique"] > 1).sum()),
            "rows_with_cvss_in_text_masked": int(pool["cvss_in_text"].sum()),
            "pool_rows_per_year": pool["year"].value_counts().sort_index().to_dict()}
    return {"pool": pool, **parts, "info": info}
