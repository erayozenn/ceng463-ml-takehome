"""Pre-audit of NVD CVE feeds (JSON 2.0, yearly files) for CVSS v3.1 regression.

Flattens each CVE into one row, then answers: how many usable rows, which
target definition, how noisy is the target, what does its distribution look like.
Run from the project root:  python src/audit_nvd.py
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "nvd"
OUT = ROOT / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def flatten(item):
    cve = item["cve"]
    desc = next((d["value"] for d in cve.get("descriptions", []) if d["lang"] == "en"), None)
    v31 = cve.get("metrics", {}).get("cvssMetricV31", [])
    prim = next((m["cvssData"]["baseScore"] for m in v31 if m["type"] == "Primary"), np.nan)
    sec = next((m["cvssData"]["baseScore"] for m in v31 if m["type"] == "Secondary"), np.nan)
    cwes = sorted({d["value"] for w in cve.get("weaknesses", []) for d in w["description"]})
    n_cpe = sum(len(n.get("cpeMatch", [])) for c in cve.get("configurations", [])
                for n in c.get("nodes", []))
    return {
        "id": cve["id"], "published": cve["published"][:10], "status": cve.get("vulnStatus"),
        "description": desc, "score_primary": prim, "score_secondary": sec,
        "has_v40": "cvssMetricV40" in cve.get("metrics", {}),
        "cwe": ";".join(cwes) if cwes else None,
        "n_refs": len(cve.get("references", [])), "n_cpe": n_cpe,
    }


rows = []
for f in sorted(RAW.glob("nvdcve-2.0-*.json.gz")):
    data = json.load(gzip.open(f))
    rows += [flatten(v) for v in data["vulnerabilities"]]
    print(f"{f.name}: {len(data['vulnerabilities'])} CVEs")
df = pd.DataFrame(rows)
df["year"] = df.published.str[:4].astype(int)
print(f"\nTotal CVEs: {len(df)}")

# 1) Status funnel: rejected CVEs are withdrawn and must be removed.
print("\n[1] vulnStatus counts\n" + df.status.value_counts().to_string())
df = df[df.status != "Rejected"].copy()

# 2) Target availability: which score exists? (defines the usable population)
has_p, has_s = df.score_primary.notna(), df.score_secondary.notna()
funnel = pd.Series({
    "non-rejected": len(df),
    "has v3.1 Primary (NVD)": int(has_p.sum()),
    "has v3.1 Secondary only (CNA)": int((~has_p & has_s).sum()),
    "has any v3.1": int((has_p | has_s).sum()),
    "no v3.1 at all": int((~has_p & ~has_s).sum()),
})
print("\n[2] Target availability\n" + funnel.to_string())
print("  share without any v3.1, by year:\n" +
      df.assign(none=~has_p & ~has_s).groupby("year")["none"].mean().mul(100).round(1).to_string())

# 3) Label noise: same CVE, two scorers.
both = df[has_p & has_s]
diff = (both.score_primary - both.score_secondary)
print(f"\n[3] CVEs scored by both NVD and CNA: {len(both)}")
print(f"  identical score: {(diff == 0).mean():.1%}; |diff|>=1: {(diff.abs() >= 1).mean():.1%}; "
      f"mean |diff|={diff.abs().mean():.2f}; NVD higher in {(diff > 0).mean():.1%}")

# Target used downstream: NVD Primary if present, else CNA Secondary.
df["target"] = df.score_primary.fillna(df.score_secondary)
use = df[df.target.notna() & df.description.notna()].copy()
print(f"\nUsable rows (target + English description): {len(use)}")

# 4) Target distribution: is it really 'continuous'?
t = use.target
print(f"\n[4] Target: mean={t.mean():.2f} median={t.median():.2f} std={t.std():.2f} "
      f"min={t.min()} max={t.max()} n_unique={t.nunique()}")
top = t.value_counts().head(10)
print("  10 most frequent values (share %):\n" + (top / len(t) * 100).round(1).to_string())
print(f"  share covered by top-5 values: {t.value_counts().head(5).sum() / len(t):.1%}")
t.value_counts().sort_index().to_csv(OUT / "nvd_target_value_counts.csv")

# 5) Missing / placeholder metadata and text sanity.
cwe_missing = use.cwe.isna() | use.cwe.str.contains("NVD-CWE-noinfo|NVD-CWE-Other", na=False)
print(f"\n[5] CWE missing or placeholder (noinfo/Other): {cwe_missing.mean():.1%}")
print(f"  distinct CWE strings: {use.cwe.nunique()}; top 5:\n" + use.cwe.value_counts().head(5).to_string())
L = use.description.str.split().str.len()
print(f"  description words: median={L.median():.0f}, p1={L.quantile(.01):.0f}, p99={L.quantile(.99):.0f}, max={L.max()}")
print(f"  duplicate descriptions: {use.description.duplicated().sum()} "
      f"(with different target: {(use.groupby('description').target.nunique() > 1).sum()} groups)")
print(f"  n_refs median={use.n_refs.median():.0f}, n_cpe zero share={(use.n_cpe == 0).mean():.1%}")
print("  rows per year:\n" + use.year.value_counts().sort_index().to_string())

use.drop(columns=["status"]).to_parquet(ROOT / "data" / "nvd_flat.parquet", index=False) \
    if __import__("importlib").util.find_spec("pyarrow") else use.to_csv(ROOT / "data" / "nvd_flat.csv", index=False)
