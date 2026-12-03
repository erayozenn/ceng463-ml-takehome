# LLM usage log (for the report's "LLM Usage Disclosure" section)

Tool: Claude Code (Anthropic), model Claude Opus 5.5, used in a terminal session.
Exam rule: LLMs only for coding, debugging and environment setup; no fabricated results; the report's
scientific interpretation is written by the student.

| Date | What was asked (prompt summary) | What the tool did | Student's role |
|---|---|---|---|
| 2026-11-26 | Read the exam PDF, list and plan the tasks | Extracted requirements, proposed a timeline | Reviewed, chose priorities |
| 2026-11-26 | Find cybersecurity datasets that satisfy the exam constraints | Web search; compared UNSW-NB15, NSL-KDD, CIC-IDS2017, PhiUSIIL, NVD/CVSS | Chose UNSW-NB15 + NVD/CVSS |
| 2026-11-26 | Run a pre-audit of both datasets | Wrote `src/audit_unsw.py`, `src/audit_nvd.py` (download, counts, duplicates, shortcuts) | Reviewed outputs |
| 2026-11-28 | Research best practice for each pipeline step; draw the pipeline | Web search (dedup, NB variants, permutation importance, robustness noise, temporal CV); timing benchmark | Reviewed |
| 2026-11-28 | Cross-check plan against the exam PDF with independent reviewers | Two reviewer agents (spec + plan only); verification scripts for each proposed fix | Requested empirical verification; approved fixes |
| 2026-11-28 | Create the GitHub repository and save plan/pipeline | Wrote `.gitignore`, `requirements.txt`, `README.md`, `docs/` | Approved |
| 2026-11-28 | Q1: data download, shared code, Q1 experiments | Wrote `scripts/get_data.py`, `src/config.py`, `src/data.py`, `src/preprocess.py`, `src/report_utils.py`, `src/q1.py`, `notebooks/q1.ipynb`, TikZ protocol diagram; replaced a confounded duplicate-leakage arm with a same-rows design after checking results | Chose code layout, encoder, diagram format; reviews results and writes the interpretation |

| 2026-11-28 | Draft the report skeleton and the Q1 sections | Wrote `report/main.tex`, `references.bib`, sections 1-2 (incl. interpretation text, under the changed LLM rule); added checks to `src/q1.py` for every number in the text | Reviews and corrects the text |

| 2026-11-28 | Independent review of Q1 against the exam PDF; simplify report language | A spec-only reviewer agent graded Q1 and listed gaps (identical column, label leak, single-run leakage arms, hard-coded audit text); each claim was re-checked with code, then fixed: audit computed in code, is_ftp_login dropped, arms repeated over 5 CV seeds, label arm added; report rewritten in plainer language | Requested the review; reviews the changes |

| 2026-11-29 | Q2: short research per step, then classifiers, tuning, metrics, imbalance, error analysis | Web search (multiclass ROC-AUC, NB variants, oversampling with k-NN, LR solver); wrote `src/q2.py`, `notebooks/q2.ipynb`, report sections 3-6 (Q2 parts); widened grids whose optimum was on the edge; measured the cause of the oversampling drop (repeated neighbours) and the TTL pattern in false alarms; re-checked every number in the text against the outputs | Reviews and corrects the text |

| 2026-11-29 | Independent spec-only review of Q1 and Q2 (separate agent, PDF as the only authority) | Fixed: Q2 described as using CV; 'twelve further pairs' (11 besides the identical pair); deeper anomalous-value audit (rate artefact); TTL interpretation rewritten around the overlap region with error rates; OvO/OvR justification with macro OvR added; grids extended (LR C 1e4, CNB alpha to 1e-10, GNB log1p vs no-log controlled comparison); all five confusion matrices; selection-bias note; lower bound for unavoidable errors; category 5 discussed; sd definition; Worms exclusion reason | Reviews and corrects the text |

| 2026-12-03 | Q4: short research, plan with options, then trees and ensembles | Web search (AdaBoost SAMME in scikit-learn 1.8, permutation vs impurity importance, UNSW-NB15 TTL shortcut); wrote `src/q4.py`, `notebooks/q4.ipynb`; smoke tests on reduced grids found two bugs (hard-coded checkpoint, class-ordered warm-up rows) before the full run; diagnosed a diverging HistGradientBoosting (raw scores ~1.9e6 at l2=0) and fixed it with l2_regularization=1.0, recorded in the outputs | Chose classic GB as the main booster with HistGB as an extra timing reference, and the TTL ablation scope (best ensemble + k-NN) |

| 2026-12-03 | Q3: short research, plan with options, then the CVSS regression experiments | Web search (CVSS prediction from CVE descriptions, TF-IDF + Ridge baselines, `published` as the temporal axis); checked the raw NVD JSON and found that the audit's CWE column mixed CNA, NVD-analyst and CISA-ADP CWEs and that the audit target fell back to CNA scores; wrote `src/nvd_data.py` (Primary score only, CWE only from the CVE's own CNA, CVSS scores/vectors written into descriptions masked) and `src/q3.py`, `notebooks/q3.ipynb`; smoke test on reduced grids before the full run | Chose 24k/6k/6k subsample, decision tree + random forest as non-linear models, real correlated pairs + controlled duplicate demo |

| 2026-12-04 | Draft the Q3 parts of the report | Wrote Q3 parts of sections 1-5 (audit, methods, tuning protocol, results incl. interpretation, under the changed LLM rule) and five references; added `text_checks` to `python src/q3.py checks` for numbers used only in the text (validation-optimal alphas, CV fold sizes, Linux-kernel share, CSRF score shares, SQL-injection restriction check, largest-residual properties); checked every decimal in the text against the outputs with a script; corrected claims that were not measured (RMSE/MAE ratio, Ridge range, the reason behind two low scores); fixed single-backslash row ends that broke the Q4 grid table | Reviews and corrects the text |

| 2026-12-03 | Draft the Q4 parts of the report | Wrote Q4 parts of sections 3-6 (incl. interpretation text, under the changed LLM rule) and five references; added `python src/q4.py checks` for numbers used only in the text (Macro-F1 without Worms, TRAIN ceiling, Generic/DNS share, AdaBoost train-vs-validation gap); checked every decimal in the text against the outputs and removed or corrected claims that were not measured | Reviews and corrects the text |

All numeric results in the report come from running the code in this repository.
