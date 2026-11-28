"""Project-wide constants: paths, seed, column groups. Imported by every experiment script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UNSW_DIR = RAW / "unsw" / "UNSW-NB15"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
SPLITS = ROOT / "results" / "splits"
for _d in (TABLES, FIGURES, SPLITS):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 463

# UNSW-NB15 columns
UNSW_CAT = ["proto", "service", "state"]
UNSW_TARGET = "attack_cat"
UNSW_DROP = ["id", "label"]          # id: row number (order leak); label: binary version of the target
UNSW_REDUNDANT = ["is_ftp_login"]    # identical to ct_ftp_cmd on every row; kept for grouping, not a model input
UNSW_SUBSAMPLE_FOLDS = (8, 3)        # take 3 of 8 StratifiedGroupKFold folds -> ~40k rows
UNSW_VAL_FOLDS = 5                   # 1 of 5 folds -> 80/20 TRAIN/VALIDATION
CLASS_ORDER = ["Normal", "Exploits", "Fuzzers", "Reconnaissance", "Generic", "DoS",
               "Analysis", "Backdoor", "Shellcode", "Worms"]
