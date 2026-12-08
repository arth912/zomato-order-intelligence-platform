# Part B: Predictive modelling — ETA, cancellation risk, neural challenger (42 marks)
Spec-ID: B-predictive-models        Version: 1        Status: Verified
Supersedes: none
Brief: Part B (Stages 1–3)

## Intent
Three models on the one Part A split. The test set is used only for final reporting.

## Requirements
Stage 1 (ETA, 18):
- REQ-B-1: Baseline predicts train mean; target is ≥30% test-RMSE reduction, reported from the FINAL log row.
- REQ-B-2: `build_features(df, freq_counts)` is step 1 of every saved pipeline via `FunctionTransformer(kw_args=...)`; train-only statistics.
- REQ-B-3: Linear-family models use `OneHotEncoder(drop="first")`; design matrix with intercept has full column rank (printed).
- REQ-B-4: Leakage register lists order_id, cancelled, refund_issued, target, and a decision for prep_time_min and rider_load.
- REQ-B-5: KNN k in odd 3..31 chosen by 5-fold CV (shuffle, 42); Ridge/Lasso/ElasticNet over ≥8 log-spaced strengths; Lasso zero count reported.
- REQ-B-6: One ETA validation split (80/20, 42) is used for every val_rmse, RF OOB comparison and XGBoost early stopping; no early stopping inside CV.
- REQ-B-7: `experiments/experiment_log.csv` has ≥12 runs, required columns, `data_version` = SHA-256 of train.csv, test_* filled only in one FINAL row.
- REQ-B-8: Residual report by city, three distance bands, and a separate "distance missing" row.
- REQ-B-9: `models/eta_pipeline.joblib` < 25 MB, loads, predicts five test rows; hash in report.
Stage 2 (cancel, 16):
- REQ-B-10: Report class counts, dummy accuracy, no-skill PR-AUC; leakage demo AUC with refund_issued and delivery_time_min.
- REQ-B-11: Five approaches compared with the same stratified 5-fold (42); SMOTE only inside an imblearn Pipeline; best by mean PR-AUC; near-tie reported.
- REQ-B-12: Hand-computed precision/recall/F1 and root Gini equal library values (asserted).
- REQ-B-13: Threshold swept 0.05..0.95 on training out-of-fold probabilities with FN=INR 120, FP=INR 15; saved to `models/cancel_threshold.json`; test cost at chosen and 0.5 reported per 1,000 orders.
- REQ-B-14: SHAP additivity (base + sum = raw margin, tol 1e-4) holds for three orders; global top-5 reported.
- REQ-B-15: `models/cancel_pipeline.joblib` < 25 MB with build_features first.
Stage 3 (neural, 8):
- REQ-B-16: MLP 64→32→1 with BatchNorm before ReLU, He init, no BN/ReLU on output; param count by formula equals `sum(numel)`.
- REQ-B-17: Weighted BCE, Adam, DataLoader batch 256, five-step loop, eval under no_grad, stratified 20% validation, scheduler, early stopping on val PR-AUC patience 8, cap 60.
- REQ-B-18: Best weights saved to `models/cancel_mlp.pt`; reload gives identical logits within 1e-6.
- REQ-B-19: Comparison with the Stage 2 model on the same test set (PR-AUC, recall, precision, cost) and ≤150-word recommendation.

## Acceptance criteria
As per the brief's Stage 1–3 acceptance lists; every figure re-runnable from `scripts/partB_*.py`.

## Test mapping
`tests/test_part_b_*.py` (marker `part_b`). Unit tests use small synthetic frames; artefact tests check files and the experiment log.

## Security & data-protection notes
Model files are loaded only from `models/`; report states never to load models from untrusted sources. No raw rows in reports.

## Out of scope
Serving (Part E).
