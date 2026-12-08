# Experimental pipeline (v3, 2026-11-28)

This file describes **what** each step does, **why** it is there, and **which exam item** it serves.
Decisions and their evidence are in [`plan.md`](plan.md); measured numbers come from `src/audit_*.py` and the
verification runs logged in `plan.md` (section "v3 scope trim").

Global rules (apply to every step):

| Rule | Why | Exam item |
|---|---|---|
| Split **before** any transformation; every transformer lives inside a `Pipeline` | Imputer/scaler/encoder/binner/TF-IDF must learn only from training rows (inside each CV training fold) | Protocol bullet 2, Q1c |
| Test sets are locked until Q5e and evaluated once | Choosing anything after seeing test scores turns the test set into a validation set | Protocol bullet 3, Q5e |
| Hyperparameters chosen on validation data / CV only | Same reason | Protocol bullet 3, Q2b, Q4e |
| Seed 463 everywhere; `shuffle=True` in every CV splitter | Reproducibility; the UNSW file is sorted by class and `StratifiedKFold` does not shuffle by default | Protocol bullet 2 |
| Reduce rows, never comparisons | Compute budget is handled by subsampling transparently | Protocol bullet 4 |

---

## A. Classification — UNSW-NB15 (Q1, Q2, Q4, Q5)

```mermaid
flowchart TD
    R1["Raw file A: 175,341 rows<br/>(named 'testing-set' — names are swapped)"] --> D1
    R2["Raw file B: 82,332 rows<br/>(named 'training-set')"] --> T1
    D1["Drop id (row number, AUC 0.95 leak)<br/>Exact dedup on features + label<br/>→ 107,740 rows"] --> G1
    G1["Group id = hash(feature vector)<br/>8,472 rows share a vector with another class<br/>→ kept, but groups never split"] --> S1
    S1["Stratified + group-aware subsample<br/>40,404 rows (3 of 8 StratifiedGroupKFold folds)"] --> S2
    S2["StratifiedGroupKFold 80/20"] --> TR["TRAIN 32,323"]
    S2 --> VA["VALIDATION 8,081"]
    T1["Drop id, dedup,<br/>remove vectors seen in file A"] --> TE["TEST 🔒<br/>(Q5e only)"]

    TR --> P["Preprocessing inside Pipeline<br/>(fit on TRAIN / CV training fold only)"]
    P --> Q2["Q2: Dummy, LR, NB, k-NN"]
    P --> Q4["Q4: DT, RF, AdaBoost, GB"]
    VA --> SEL["Model selection<br/>VALIDATION Macro-F1"]
    Q2 --> SEL
    Q4 --> SEL
    SEL --> Q5A["Q5a: ≥4 frozen candidates<br/>5-fold StratifiedGroupKFold on TRAIN<br/>mean ± std + OOF predictions"]
    Q5A --> Q5C["Q5c: paired bootstrap on OOF<br/>unit = flow, B = 2,000"]
    VA --> Q5B["Q5b: robustness<br/>x' = x·exp(ε·z), ε ∈ {0,.1,.25,.5,1}"]
    SEL --> Q5B
    Q5C --> Q5D["Q5d: multi-criteria table<br/>+ weight sensitivity"]
    Q5B --> Q5D
    Q5D --> FR["frozen_config.json<br/>committed before test"]
    FR --> Q5E["Q5e: one evaluation on TEST"]
    TE --> Q5E
```

### A1. Data preparation (Q1a, Q1b)
| Step | What it does | Why | Evidence |
|---|---|---|---|
| Assign files by row count | Uses the 175,341-row file as training | The distributed file names are swapped; trusting names would silently reverse the study | audit [file names] |
| Drop `id` | Removes the row number | File sorted by class → `id` alone gives AUC 0.95 (order leak) | audit [7], [8] |
| Exact dedup | Removes identical rows (features + label) | 38.6% duplicates; Generic 40,000 → 4,181; duplicates across folds = memorisation | audit [3]; leakage demo |
| Group ids | Hash of the feature vector | Identical vectors with different labels must not straddle train/validation | 0 straddling groups (verified) |
| 40k subsample | Stratified, group-aware | GradientBoosting (10 classes) costs ~1.1 s per iteration on 20k rows; rare classes still measurable (Worms: 9 in VALIDATION) | timing run |
| Test cleaning | Dedup + remove vectors seen in training | 10.4% of test vectors occur in training | audit [4] |
| Q1b | 200 seeds: stratified vs plain random split, class-share deviation per class | Quantifies when random sampling fails (rare classes) | — |

### A2. Preprocessing per model family (Q1c)
| Family | Categorical (proto, service, state) | Numeric (39 columns) | Why |
|---|---|---|---|
| LR, k-NN, GaussianNB | `OneHotEncoder(handle_unknown="ignore", min_frequency=20)` | `SimpleImputer(median)` → `log1p` → `StandardScaler` | Distances and linear weights are scale-sensitive; skew up to 45 (sbytes median 430, max 12.9M) |
| CategoricalNB | `OrdinalEncoder(handle_unknown="use_encoded_value")` + `min_categories` | `KBinsDiscretizer(quantile, quantile_method set explicitly)` | Models category frequencies; unseen `state` ACC/CLO only occur in test (verified to run) |
| DT, RF, AdaBoost, GB | One-hot | `SimpleImputer(median)`, no scaling | Splits are thresholds, scale-invariant; GB/AdaBoost reject NaN (verified) |

`service = "-"` (54% of rows) is kept as its own category: it is a documented placeholder ("not much used service"), not a NaN.

### A3. Leakage demonstration (Q1d) — invalid arms are labelled and used only here
| Arm | Model | Verified effect | Lesson |
|---|---|---|---|
| VALID | Pipeline fitted inside each fold | baseline | — |
| INVALID-A: duplicates kept (same n) | k-NN | Generic F1 0.870 → 0.988, DoS 0.162 → 0.343; Macro-F1 only +0.009 | Inflation hides in per-class metrics |
| INVALID-B: `id` as a feature | RF | Macro-F1 +0.034 | Target-derived (order) feature |
| INVALID-C: scaler + SelectKBest on all rows | LR | ~0 on real features; on noise-only features 0.120 → 0.257 (chance ≈ 0.11) | Leak is real but masked by strong features; still invalid |

### A4. Q2 — fundamental classifiers
- Dummy (most frequent); LR: `C` × `class_weight`; NB: GaussianNB `var_smoothing` vs CategoricalNB `alpha` (representation = second comparison); k-NN: `k` × `weights`.
- Selection: VALIDATION Macro-F1 for every model.
- Metrics: Accuracy, Macro-F1, per-class P/R/F1 + support, confusion matrices, multiclass ROC-AUC (OvO-macro, justified: insensitive to class imbalance).
- Thresholds: Normal-vs-attack score `1 − P(Normal)` → ROC, PR, ROC-AUC, PR-AUC, threshold sweep.
- Imbalance: LR with vs without `class_weight="balanced"`, everything else fixed; per-class recall before/after.
- Error analysis: ≥10 misclassified VALIDATION flows, categorised (conflicting-vector groups, rare classes, `service="-"`, TTL).

### A5. Q4 — trees and ensembles
- DT: criterion gini / entropy / log_loss × `max_depth` × `min_samples_leaf` × `ccp_alpha`; depth-3 tree drawn, 3 decision paths read.
- RF: `n_estimators`, `max_depth`, `max_features` with train-vs-validation curves.
- AdaBoost, GB: `n_estimators` × `learning_rate`; one fit per learning rate, `staged_predict` gives the whole curve (GB is sequential, ~10 trees per iteration).
- Timing: `n_jobs=1` for all, warm-up + timed run, fit and predict time.
- Importance: built-in (summed per original column) vs permutation importance on VALIDATION over raw columns; misleading cases: correlated features (sbytes/spkts/smean, sttl/ct_state_ttl), impurity bias, TTL shortcut.

### A6. Q5 — robustness, uncertainty, selection
- Robustness: relative measurement noise `x' = x·exp(ε·z)` on raw VALIDATION inputs (same z for all models, flags excluded, integers rounded). Verified curve: RF 0.538 → 0.297, LR 0.457 → 0.313 over ε 0 → 1.
- Paired bootstrap: OOF predictions from the same splitter for both models; Macro-F1 recomputed per resample (`labels=` all classes, `zero_division=0`); 95% percentile CI.
- Multi-criteria: performance, robustness, interpretability (1–5 rubric), training/inference cost, implementation complexity (1–5 rubric); weights justified; sensitivity analysis.
- Freeze: `results/frozen_config.json` (hyperparameters, refit set = TRAIN, weights, tie-break, chosen model) committed before the test run.

---

## B. Regression — NVD CVSS v3.1 (Q3)

```mermaid
flowchart TD
    N1["NVD JSON 2.0 feeds 2021–2025<br/>167,591 CVEs"] --> N2["Remove Rejected<br/>keep NVD Primary v3.1 score<br/>drop rows published in 2026"]
    N2 --> N3["Global dedup by description<br/>(keep earliest; drop conflicting scores)"]
    N3 --> N4["Drop target-derived and late fields:<br/>vector components, exploitability/impact,<br/>severity, CNA scores, n_cpe, n_refs, NVD-analyst CWE"]
    N4 --> NT["TRAIN 2021–2023 (24k)"]
    N4 --> NV["VALIDATION 2024 (6k)"]
    N4 --> NX["TEST 2025 (6k) 🔒"]
    NT --> NP["Pipeline (fit on TRAIN / CV fold)<br/>TF-IDF 1–2 grams on description<br/>CNA CWE one-hot (missing = category)<br/>text numerics → log1p → StandardScaler"]
    NP --> NM["Dummy, OLS (reduced features), Ridge, Lasso,<br/>DecisionTree, RandomForest"]
    NM --> NC["α via forward-chaining CV by year<br/>2021→2022, 2021–22→2023 (neg MAE)"]
    NC --> NE["Complexity curves, shrinkage/sparsity,<br/>MAE/RMSE/R², residual analysis on VALIDATION"]
    NE --> NF["One evaluation on TEST"]
    NX --> NF
```

| Step | Why | Evidence |
|---|---|---|
| Target = NVD Primary only | One consistent scorer; NVD vs CNA differ by ≥1 point in 45.6% of 65,220 double-scored CVEs (mean 1.07) | audit [3] |
| Publication-time features only | NVD-analyst CWE / CPE are added when scoring; references grow with age | 68.4% have a CNA-provided CWE |
| Temporal split | Random CV over-estimates performance under concept drift; mimics "train on the past, score new CVEs" | literature; ~14–25k rows per year |
| Forward-chaining CV | Shuffled k-fold inside a temporal block assumes exchangeability | verified: picks α = 1, VALIDATION MAE 0.937 vs Dummy 1.502 |
| OLS on reduced set | OLS on thousands of TF-IDF columns is rank-deficient | rank / condition number reported |
| Interpretation anchors | Target is quasi-discrete (83 values, top-5 = 47%) → striped residuals; label-noise floor ~1.07 | audit [4] |

---

## Outputs
`results/tables/*.csv|.tex`, `results/figures/*.pdf`, `results/frozen_config.json`, `results/audit/*`,
LaTeX report in `report/` (9 required sections); LLM use is described in its LLM Usage Disclosure section.
