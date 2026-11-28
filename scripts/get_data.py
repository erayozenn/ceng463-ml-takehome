"""Download the raw data and verify it against data/checksums.txt.

Usage (from the project root):  python scripts/get_data.py

- UNSW-NB15: partitioned CSVs from a Hugging Face mirror, pinned to a fixed revision
  (original dataset: Moustafa & Slay, UNSW Canberra, 2015). Must match the checksum exactly.
- NVD: CVE JSON 2.0 yearly feeds 2021-2025 from NIST. NIST regenerates these daily, so a fresh
  download will NOT match the 2026-11-26 snapshot used in the report; the script warns instead of failing.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

HF_UNSW = "https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15/resolve/3eb02c4a0a29866b7abcb5ef77c45cf4fcc8f6b0/Archives/UNSW-NB15.zip"
HF_FEATURES = "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/8ad6b19373f143086a66f52b0d6035a6959d83a9/NUSW-NB15_features.csv"
NVD = "https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-{year}.json.gz"
FILES = {
    "unsw/UNSW-NB15.zip": HF_UNSW,
    "unsw/NUSW-NB15_features.csv": HF_FEATURES,
    **{f"nvd/nvdcve-2.0-{y}.json.gz": NVD.format(year=y) for y in range(2021, 2026)},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_hashes() -> dict:
    out = {}
    for line in (ROOT / "data" / "checksums.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split()
            out[name] = digest
    return out


def main() -> int:
    expected = expected_hashes()
    failed = False
    for rel, url in FILES.items():
        dest = RAW / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            print(f"downloading {rel} ...")
            urllib.request.urlretrieve(url, dest)
        ok = sha256(dest) == expected[rel]
        if ok:
            print(f"  OK       {rel}")
        elif rel.startswith("nvd/"):
            print(f"  WARNING  {rel}: differs from the 2026-11-26 snapshot (NVD feeds change daily)")
        else:
            print(f"  MISMATCH {rel}: checksum does not match - do not use this file")
            failed = True

    zpath = RAW / "unsw" / "UNSW-NB15.zip"
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():                      # refuse path traversal in the archive
            if info.filename.startswith("/") or ".." in info.filename:
                raise ValueError(f"unsafe path in archive: {info.filename}")
        z.extractall(RAW / "unsw")
    print("extracted UNSW-NB15 CSVs (note: file names inside the archive are swapped; code assigns by row count)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
