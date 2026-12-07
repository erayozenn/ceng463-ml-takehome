# CENG 463 — Machine Learning Take-Home Midterm (Fall 2026–27)

Two machine-learning problems from cybersecurity:

- **Classification (Q1, Q2, Q4, Q5):** network intrusion detection — predict the attack category of a network flow
  (UNSW-NB15, 10 classes).
- **Regression (Q3):** vulnerability severity — predict the CVSS v3.1 base score of a CVE from information available at
  publication (NVD CVE feeds 2021–2025).

Plan and decisions: [`docs/plan.md`](docs/plan.md) · Pipeline with diagrams: [`docs/pipeline.md`](docs/pipeline.md) ·
LLM usage summary: [`docs/llm_log.md`](docs/llm_log.md)

## Environment
Python 3.14.10, Windows 11, Intel i5-12450H, 15.7 GB RAM, no GPU.

```bash
pip install -r requirements.txt
```

## Data
Raw data is not committed. Sources:
- UNSW-NB15 partitioned CSVs — Hugging Face mirror `Mireu-Lab/UNSW-NB15` (`Archives/UNSW-NB15.zip`);
  original: Moustafa & Slay, UNSW Canberra. Note: inside this archive the file *names* are swapped
  (`UNSW_NB15_testing-set.csv` has the 175,341 training rows); scripts assign files by row count.
- NVD CVE JSON 2.0 yearly feeds: `https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-<year>.json.gz`, 2021–2025
  (snapshot downloaded 2026-11-26).

```bash
python scripts/get_data.py   # downloads into data/raw/, verifies SHA-256 against data/checksums.txt
```
UNSW-NB15 files are pinned to Hugging Face revisions and must match exactly. NVD feeds are regenerated daily by NIST,
so a checksum mismatch there is only a warning (the snapshot used for the report is dated in `data/checksums.txt`).

## Reproduce
```bash
python scripts/get_data.py          # data
python src/audit_unsw.py            # UNSW-NB15 pre-audit -> results/audit/
python src/audit_nvd.py             # NVD pre-audit -> results/audit/, data/nvd_flat.csv (.parquet if pyarrow is installed)
python src/q1.py                    # Q1 (~17 min) -> results/tables/q1*, results/figures/q1*, results/splits/
python src/q2.py                    # Q2 (~6 min) -> results/tables/q2*, results/figures/q2*, results/q2_best.json
python src/q3.py                    # Q3 CVSS regression (~25 min) -> results/tables/q3*, results/figures/q3*, results/q3_best.json
python src/q4.py boost              # Q4 boosting curves (~21 min, 9 parallel processes) -> results/q4_boost.json
python src/q4.py main               # Q4 trees, forest, comparison, importance (~26 min) -> results/q4_best.json
python src/q5.py                    # Q5 (a)-(d) + results/frozen_config.json (~20 min); commit the frozen file, then:
python src/q5.py test               # Q5 (e) single TEST evaluation (UNSW-NB15 and the Q3 NVD 2025 split); refuses to run unless frozen_config.json is committed (see below)
python src/q4_dt_importance.py      # importance of the selected decision tree on VALIDATION (~1 min, needs the q5 model cache) -> results/tables/q4_dt_importance*
python src/replot_figures.py        # redraw six figures at print size from saved outputs (~1 min; refits TRAIN models only)
python src/q3.py checks             # print the numbers quoted in the report from the saved outputs (also q4.py, q5.py)
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/q1.ipynb notebooks/q2.ipynb notebooks/q3.ipynb notebooks/q4.ipynb notebooks/q5.ipynb   # display outputs
```
Notes:
- NVD snapshot: the submission archive includes `data/nvd_q3.csv`, the flattened rows of the 2026-11-26 NVD snapshot
  that `src/nvd_data.py` uses as a cache, so Q3 and Q5 reproduce exactly without the raw feeds (a fresh NVD download
  differs, because NIST regenerates the feeds daily).
- Test lock: in a git clone, `q5.py test` requires `results/frozen_config.json` to be committed and unchanged; in a copy
  without `.git` (e.g. the unpacked archive) it checks the file against `results/frozen_config.sha256` instead.
- Raw data (`data/raw/`) and fitted models (`data/q5_models.joblib`) are not included; they are downloaded or rebuilt.

The fixed TRAIN / VALIDATION / TEST partition is built by `src/data.py` (seed 463); the row ids of each split are
saved in `results/splits/` so the partition can be checked independently.

## Layout
```
docs/      plan, pipeline, LLM usage summary
src/       shared code (config, data, preprocess, report_utils), audit and question scripts
scripts/   data download
notebooks/ one thin notebook per question (displays saved outputs)
results/   tables, figures, audit outputs, frozen config
report/    LaTeX report
```

Seed for all experiments: 463.
