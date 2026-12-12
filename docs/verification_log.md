# Verification log

Real command output, pasted after each run (CLAUDE.md step 4). Newest part last.

## Part C — spec C-customer-intelligence v1 (2026-12-12)

Environment: Python 3.12, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, joblib 1.6.0, pytest 9.2.0.

Red first (tests written before src/ modules existed):
```
16 failed, 123 deselected in 1.05s
```

`PYTHONPATH=. python scripts/partC_intelligence.py` (run twice; the report was byte-identical between runs):
```
segmentation: K=3 silhouette=0.706 seed ARI=1.0000 ward ARI=1.0000
anomaly: best by train F1 = c) IsolationForest (contamination 0.01), test F1 = 1.0000
chosen K=3 | anomaly F1=1.0000 | recommender RMSE=0.7102
```

`pytest -m part_c -v`:
```
tests/test_part_c_intelligence.py::test_segment_pipeline_scales_and_excludes_ids PASSED [  6%]
tests/test_part_c_intelligence.py::test_k_sweep_picks_true_k_on_blobs PASSED [ 12%]
tests/test_part_c_intelligence.py::test_stability_and_ward_agreement PASSED [ 18%]
tests/test_part_c_intelligence.py::test_profile_and_saved_pipeline_reload PASSED [ 25%]
tests/test_part_c_intelligence.py::test_report_segmentation_sections PASSED [ 31%]
tests/test_part_c_intelligence.py::test_anomaly_features_and_zero_items PASSED [ 37%]
tests/test_part_c_intelligence.py::test_detectors_fit_on_train_only PASSED [ 43%]
tests/test_part_c_intelligence.py::test_hand_f1_matches_sklearn PASSED   [ 50%]
tests/test_part_c_intelligence.py::test_truth_used_only_for_scoring PASSED [ 56%]
tests/test_part_c_intelligence.py::test_report_anomaly_table PASSED      [ 62%]
tests/test_part_c_intelligence.py::test_split_and_sparsity PASSED        [ 68%]
tests/test_part_c_intelligence.py::test_als_learns_interaction_and_handles_cold_start PASSED [ 75%]
tests/test_part_c_intelligence.py::test_top_n_excludes_seen_and_hit_rate PASSED [ 81%]
tests/test_part_c_intelligence.py::test_report_recommender_results PASSED [ 87%]
tests/test_part_c_intelligence.py::test_report_has_limitations_and_no_raw_ids PASSED [ 93%]
tests/test_part_c_intelligence.py::test_script_prints_summary_line PASSED [100%]
====================== 16 passed, 123 deselected in 2.30s ======================
```

`python scripts/check_specs.py` / `python scripts/check_repo_policy.py`:
```
specs: OK
repo policy: OK
```

`bandit -q -r src/segmentation.py src/anomaly.py src/recommender.py scripts/partC_intelligence.py`:
```
bandit exit 0
```

Not run here: Part A/B tests (xgboost, torch and shap were not installed in this environment; Part C does not import them).
Known unrelated failure in `pytest -m "foundation or security"`: `test_required_dirs_exist[prompts]` (the `prompts/` folder belongs to Part D and does not exist yet); 82 other foundation/security tests pass.
