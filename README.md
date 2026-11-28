# CENG 463 — Machine Learning Take-Home Midterm (Fall 2026–27)

Two machine-learning problems from cybersecurity:

- **Classification (Q1, Q2, Q4, Q5):** network intrusion detection — predict the attack category of a network flow
  (UNSW-NB15, 10 classes).
- **Regression (Q3):** vulnerability severity — predict the CVSS v3.1 base score of a CVE from information available at
  publication (NVD CVE feeds 2021–2025).

Plan and decisions: [`docs/plan.md`](docs/plan.md) · Pipeline with diagrams: [`docs/pipeline.md`](docs/pipeline.md) ·
LLM usage log: [`docs/llm_log.md`](docs/llm_log.md)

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

A download script with SHA-256 verification will be added as `scripts/get_data.py`.

## Reproduce (so far)
```bash
python src/audit_unsw.py    # UNSW-NB15 pre-audit -> results/audit/
python src/audit_nvd.py     # NVD pre-audit -> results/audit/, data/nvd_flat.csv
```

## Layout
```
docs/      plan, pipeline, LLM log
src/       shared code and audit scripts
results/   tables, figures, audit outputs, frozen config
report/    LaTeX report
```

Seed for all experiments: 463.
