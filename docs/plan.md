# CENG463 Take-Home — Study Plan and Pipeline v2 (2026-11-28, after cross-review)

Official deadline: 2026-12-08 23:59 (moved from 2026-12-01; upload zip to the Teams assignment; email not accepted).
Own target: upload on 2026-12-04 (4 days of buffer).
Python 3.14, scikit-learn 1.8, pandas 3.0. Hardware: i5-12450H (hybrid P/E cores), 15.7 GB RAM, no GPU. Global seed: 463.
v2 changes are marked [v2]; the review log is at the end.

## Research questions [v2]
- RQ1 (Q1): How much do duplicates, ordering artefacts and preprocessing leakage inflate the measured performance of an intrusion detector on UNSW-NB15?
- RQ2 (Q2, Q4): How do linear, probabilistic, instance-based, single-tree and ensemble classifiers compare on attack-category detection, especially on rare attack classes?
- RQ3 (Q3): How well can the severity of a vulnerability (CVSS v3.1) be predicted from information available when it is published, and how do complexity and regularisation affect generalisation?
- RQ4 (Q5): Which detector is the most defensible choice when performance, robustness, uncertainty and cost are all considered?

## Datasets
### A) Classification — UNSW-NB15 (Q1, Q2, Q4, Q5)
UNSW Canberra Cyber Range (2015): real normal traffic + attack traffic generated with IXIA PerfectStorm in a real testbed (justified as a "real" capture; the synthetic attack traffic is discussed as a threat to validity).
Official partitioned CSVs from a Hugging Face mirror (Mireu-Lab/UNSW-NB15); row counts match the official 175,341 / 82,332. Cite Moustafa & Slay (2015, 2016).
Target: `attack_cat` (10 classes). Features: 3 categorical (proto, service, state), 39 numeric (+ `id`, dropped).

Measured pre-audit facts: file names swapped (assign by row count); no NaN; `service="-"` in 54%; `id` AUC 0.95 (file sorted by class);
exact duplicates 38.6% (train file) / 32.0% (test file); after exact dedup 107,740 rows, Generic 40,000 -> 4,181;
[v2] 8,472 deduplicated rows share their feature vector with a row of a DIFFERENT class (Analysis 1,201 of 1,594; Backdoor 1,132 of 1,535; Fuzzers 1,548; Exploits 1,427; DoS 1,329; Recon 1,313);
10.4% of test rows have an identical feature vector in the train file; `state` ACC/CLO only in test; heavy skew (sbytes std/median = 234);
`sttl` alone AUC 0.88; prior shift (Normal 31.9% train vs 44.9% test).
[v2] Note: test-file class distribution and dedup rates were computed during the audit; only label-free test properties influence decisions, and test priors are never used (e.g. not for class weights).

### B) Regression — NVD CVE, target = NVD Primary CVSS v3.1 base score (Q3)
NVD JSON 2.0 yearly feeds 2021–2025, downloaded 2026-11-26 (snapshot hashes recorded). Rejected removed.
[v2] Only features available at publication time:
- English description -> TF-IDF
- CNA-provided CWE only (68.4% of Primary-scored CVEs have one; missing/NVD-only -> "missing" category). NVD-analyst CWE excluded (added at scoring time).
- Text-derived numeric features: description length (words), number of version strings, number of digits, has "remote", has "authenticated" ... (fixed list, defined before modelling).
- [v2] Dropped: n_cpe (analyst-added CPE configurations), n_refs (grows after publication -> age confound), all CVSS vector components, exploitability/impact scores, severity, CNA scores (target-derived).
Facts: inter-rater |diff| mean 1.07 (label-noise floor); 83 distinct target values, top-5 = 47%; Primary rows per year 2021: 14,256 / 2022: 22,293 / 2023: 25,588 / 2024: 22,933 / 2025: 16,553 / 2026: 1,467; target mean ~7.0 every year; only 54 descriptions of 2024–25 also occur in 2021–23.

## Pipeline A — UNSW-NB15
1. Drop `id`. Exact dedup (features + label). [v2] Compute a feature-vector hash per row = GROUP id. Conflicting-label groups are KEPT (dropping them would delete ~75% of Analysis/Backdoor) but every split is group-aware so identical feature vectors never straddle train/validation or CV folds; the conflicts are reported as irreducible error.
2. Test file: dedup; remove rows whose feature vector occurs in the train file ("novel flows" test set). Report its size and class counts (single test set, see v3).
3. Stratified (by class), group-aware subsample of 40k from the deduplicated train file -> StratifiedGroupKFold-based 80/20 split -> TRAIN ~32k / VALIDATION ~8k (seed 463, shuffle=True). Exact sizes per split and per class reported in a table.
4. Preprocessing — every transformer lives INSIDE the Pipeline passed to fit / GridSearch / cross_val_*, so it is refit in each training fold:
   - categorical: OneHotEncoder(handle_unknown="ignore", min_frequency=20)
   - numeric: SimpleImputer(median) -> log1p -> StandardScaler (LR, k-NN, GaussianNB)
   - trees/ensembles: SimpleImputer(median) + one-hot, no scaling [v2: GB/AdaBoost reject NaN — verified]
   - CategoricalNB: KBinsDiscretizer(strategy="quantile", quantile_method set explicitly, encode="ordinal") + OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=K) and CategoricalNB(min_categories) [v2]
   - k-NN: the mixing of standardised numerics and 0/1 dummies is justified/discussed [v2]
5. All CV objects: StratifiedGroupKFold / StratifiedKFold with shuffle=True, random_state=463 [v2: default is shuffle=False — verified].
6. Q1b: stratified vs random split over 200 seeds; max/mean absolute class-proportion deviation per class; discussion of when each fails (random: rare classes like Worms; stratified: grouped/duplicate dependence, temporal drift, class count < k).
7. [v3] Q1d leakage demo, one 5-fold CV, same n in all arms, each invalid arm explicitly labelled:
   - INVALID-A (main): duplicates kept — k-NN, per-class F1 reported (verified: Generic F1 0.870 -> 0.988, DoS 0.162 -> 0.343; Macro-F1 only +0.009, so per-class view is essential; prior change noted as a confounder).
   - INVALID-B: `id` kept as a feature (target-derived through file order) — RF (verified: Macro-F1 +0.034).
   - INVALID-C: scaler + SelectKBest(k=10) fitted on all rows, in two conditions (verified 2026-11-28):
     (i) real UNSW features: ~0 effect at n = 300 … 32,000, even with 1,000 added noise columns — strong real features always win the top-10, so selection does not change;
     (ii) control with the real labels and 1,000 pure-noise features (no signal): VALID 0.120 vs INVALID 0.257 Macro-F1 at n = 300 (chance ~0.11); +0.020 at n = 2,000.
     Conclusion: the leak is real and grows when signal is weak and n is small; on this dataset strong features mask it. The protocol is still invalid regardless of effect size.
   "Why the improvement is untrustworthy" explained for each.
8. Q2: Dummy(most_frequent), LR (C x class_weight), NB (GaussianNB var_smoothing vs CategoricalNB alpha = representation comparison), k-NN (k x weights).
   Grids listed explicitly in config. Selection metric: VALIDATION Macro-F1, same protocol for all.
   Metrics: Accuracy, Macro-F1, per-class P/R/F1 with support, confusion matrices, multiclass ROC-AUC OvO-macro (insensitive to imbalance), labels= all 10 classes [v3].
   [v2] Decision thresholds: Normal-vs-attack detection from 1 − P(Normal): ROC, PR curves, ROC-AUC, PR-AUC and a threshold sweep (recall/FPR trade-off) on VALIDATION.
   Imbalance: class_weight balanced vs none with all else fixed; per-class recall/error before vs after; discussion that accuracy hides failures.
   Error analysis: >= 10 misclassified VALIDATION rows, categorised (conflicting-label groups, rare classes, service="-", TTL), linked to inputs, concrete improvements proposed.
9. Q4: DT (criterion gini vs entropy vs log_loss; max_depth, min_samples_leaf, ccp_alpha), RF (n_estimators, max_depth, max_features) with train-vs-val curves for each parameter,
   AdaBoost and GB (n_estimators x learning_rate via staged_predict) + best Q2 model.
   [v2] Tree correlation: mean pairwise correlation of individual RF tree predictions vs max_features (measured, not only explained). Figure: Macro-F1 vs n_estimators for both boosters.
   Timing [v2]: n_jobs=1 for all models when timing, warm-up + median of 3 runs, fit time and predict time, on AC power.
   Importance [v2]: permutation importance on VALIDATION over RAW columns through the full pipeline; built-in importance summed per original feature. Misleading cases: correlated features, impurity bias, TTL shortcut.
   [v2] Ablation: best model without sttl/dttl/ct_state_ttl (threat to validity).
   Depth-3 tree visualised, 3 decision paths interpreted.
10. Q5: frozen candidates LR, NB or k-NN, RF, GB (>= 4, linear/probabilistic + ensemble) -> StratifiedGroupKFold(5, shuffle, 463) on TRAIN, mean ± std, OOF predictions (same splitter for all models).
   [v3] Robustness (ONE scenario, relative measurement noise): applied to raw VALIDATION inputs before the pipeline, identical rows for all models:
   x' = x * exp(eps * z), z ~ N(0,1) drawn once (seed 463), eps in {0, 0.1, 0.25, 0.5, 1.0}; integer columns rounded; flag/low-cardinality columns
   (<= 5 distinct values) excluded. Zeros stay zero (noise cannot invent traffic). Plot Macro-F1 vs eps.
   (Verified 2026-11-28: raw std-scaled noise destroys data — at eps=0.1, 89.7% of rows change sbytes by >100%; log-space additive noise
   produces negative values -> log1p = -inf. Multiplicative noise gives a graded curve: RF 0.538->0.297, LR 0.457->0.313.)
   Paired bootstrap: unit = one flow, B = 2,000, Macro-F1 recomputed per resample with labels= all classes, zero_division=0; 95% percentile CI of the difference; conditional interpretation (fold models, this population; not test performance, not causal).
   Multi-criteria table: ordinal 1–5 rubrics defined for interpretability and implementation complexity; weights justified; sensitivity analysis (weight perturbation grid + leave-one-criterion-out).
11. [v2] Freeze before test: results/frozen_config.json (hyperparameters, GB n_estimators, refit set = TRAIN only, weights, tie-break, selected model) with SHA-256 and timestamp, committed to git BEFORE the test run.
    Then one evaluation of all frozen candidates on the test set. Limitations and threats to validity written up.

## Pipeline B — NVD CVSS
1. Remove Rejected; keep NVD Primary v3.1 rows; drop rows published in 2026. [v2] Global dedup by description (keep earliest published; drop groups with conflicting scores) before splitting; split by the `published` field.
2. Temporal split: TRAIN = 2021–2023, VALIDATION = 2024, TEST = 2025 (locked). Size decided now: stratified-by-year subsample TRAIN 24k / VAL 6k / TEST 6k, identical for all models [v2].
3. Pipeline (fit on TRAIN / inside CV training folds): TfidfVectorizer(1–2 grams, sublinear_tf, min_df=5, max_features = complexity parameter) — not rescaled;
   CWE -> OneHot(handle_unknown="ignore", missing = own category); text-derived numerics -> log1p -> StandardScaler. Whole Pipeline inside GridSearchCV.
4. Models: Dummy(mean), OLS on a reduced feature set (numerics + CWE + top-500 terms; rank and condition number reported) [v2], Ridge, Lasso, DecisionTreeRegressor, RandomForestRegressor (max_features capped, timed).
5. [v2] Alpha tuning by forward-chaining CV by year inside TRAIN (2021 -> 2022, 2021–22 -> 2023), scoring = neg MAE; RMSE also reported.
6. Q3a audit: target distribution, correlation matrix of numeric features + top correlated n-gram pairs, outlier audit (length, digits), missing CWE.
7. Complexity curves: tree depth; number of TF-IDF features (OLS/Ridge). Train vs validation; bias–variance; double-descent near p ≈ n discussed.
8. Shrinkage paths (Ridge vs Lasso), sparsity count vs alpha, correlated n-grams. Predictions clipped to [0, 10].
   MAE, RMSE, R² in CVSS points; compared with Dummy and with the 1.07 inter-rater floor; pred-vs-actual and residual-vs-pred plots (banding from the quasi-discrete target explained); >= 5 largest validation residuals read and explained. Test once.

## Reproducibility and deliverables [v2]
- scripts/get_data.py: downloads from the HF mirror (repo id + commit revision) and NVD feed URLs, verifies SHA-256 recorded in data/checksums.txt.
- requirements.txt with pinned versions; environment.txt (CPU, RAM, OS, Python, library versions); README with exact commands; the same appendix in report §9.
- Public GitHub repo (tested logged out); link in the report.
- Saved tables (CSV + LaTeX) and figures; split-size table per dataset and class.
- References: Moustafa & Slay (UNSW-NB15), NVD/NIST, scikit-learn, pandas, cited papers.
- docs/llm_log.md: dated log of LLM prompts/tools from 2026-11-26 for the LLM Usage Disclosure.
- Report sections mapped: §1 RQs + datasets, §2 Q1 audit/leakage, §3 methods Q1–Q5, §4 grids/seeds/environment, §5 results, §6 error analysis/robustness/uncertainty/limitations, §7 selection + test, §8 LLM disclosure, §9 references + appendix.
- Interpretation paragraphs are written by the student (exam LLM rule).

## Timeline
11-28: shared src/, data scripts + checksums, Q1.
11-29: Q2 + Q4 (GB in background).
11-30: Q3.
12-01: Q5 (freeze commit, then the single test evaluation). All experiments done.
12-02 – 12-03: LaTeX report (student writes interpretation paragraphs; Claude prepares skeleton, tables, figures, methods details).
12-04: final check, repo public or access granted, zip, Teams upload.
12-05 – 12-08: buffer only.

## v3 scope trim — stay close to the PDF (2026-11-28)
- One test set per dataset: UNSW = deduplicated official test with train-overlapping feature vectors removed (sizes + class counts reported). No second test variant.
- Multiclass ROC-AUC: OvO-macro only, justified (insensitive to class imbalance per scikit-learn docs).
- Imbalance intervention: class_weight on LR only (PDF asks for "at least one"); no sample_weight for GB.
- Timing: n_jobs=1 for all models, one warm-up then one timed run.
- Optional, only if time remains (not required by the PDF): RF tree-correlation measurement (PDF asks to explain), TTL ablation.
- Verified prototypes (scratchpad, 2026-11-28): group-aware 40k split (0 groups straddle, class shares identical to pool, Worms 9 in VAL);
  group-aware vs plain CV for k-NN 0.519±0.004 vs 0.481±0.017; CategoricalNB with unknown-category handling runs on ACC/CLO rows;
  CVSS Ridge with forward-chaining CV: alpha=1, VAL-2024 MAE 0.937 vs Dummy 1.502.

## Review log (2026-11-28)
Two spec-only reviewers (exam PDF + plan v1 only) and the author's own data checks. Accepted: group-aware splits, explicit refit/freeze rule, log-space noise, publication-time-only CVSS features, global description dedup, forward-chaining CV, reduced-feature OLS, shuffle=True, fair timing, controlled leakage arms, CategoricalNB unknown handling, OvO AUC, threshold analysis, tree-correlation measurement, raw-column permutation importance, provenance hashes, research questions, explicit deliverables.
Not adopted: dropping conflicting-label groups (would remove ~75% of Analysis/Backdoor; group-aware split used instead). Refit on TRAIN only (models evaluated in validation/Q5 are exactly the ones tested; simpler and consistent).
