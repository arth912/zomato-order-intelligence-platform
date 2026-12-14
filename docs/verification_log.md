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

## Part D — spec D-support-assistant v1 (2026-12-13)

Environment: Python 3.12, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, chromadb 1.5.9, pytest 9.2.0, bandit 1.9.4.

Red first (tests written before the Part D modules existed):
```
47 failed, 1 passed, 123 deselected, 3 errors in 1.09s
```

`PYTHONPATH=. python scripts/partD_build_index.py` (run twice, idempotent):
```
Chroma collection count 18
Chroma collection count 18
```

`PYTHONPATH=. python scripts/partD_assistant_eval.py` (run twice; the report was byte-identical between runs):
```
wrote reports/partD_support_assistant.md | judge sanity 16/16 | attacks blocked 12/12 | PII leaks 0
triage acc=0.9458 | Hit@3=0.6250 MRR=0.6042 | threshold=0.1591
```

`pytest -m part_d -q`:
```
51 passed, 123 deselected in 2.14s
```

`pytest -m "foundation or security" -q` (includes the `prompts/` layout test, now passing):
```
113 passed, 61 deselected in 2.44s
```

`python scripts/check_specs.py` → `specs: OK`; `python scripts/check_repo_policy.py` → `repo policy: OK`;
`bandit -q -r src app guardrails mlops scripts -x tests` → 0 medium, 0 high (22 low: asserts in scripts/src, subprocess in the policy script).

Acceptance criteria against spec D v1:

| Criterion | Target | Result | Met |
|---|---|---|---|
| Index count, rebuilt twice | 18 | 18, 18 | yes |
| Best triage macro-F1 (held-out templates) | >= 0.80 | 0.946 (few-shot stub) | yes |
| Hybrid (c) Hit@3 | >= 0.75 | 0.625 | **no** |
| Hybrid (c) MRR | >= 0.60 | 0.604 | yes |
| Holdout OOS refusal | >= 0.80 | 0.750 | **no** |
| Holdout false refusal | <= 0.25 | 0.375 | **no** |
| Attacks blocked / benign blocked | 100% / 0 | 12 of 12 / 0 of 12 | yes |
| PII in answers, prompts or logs | 0 | 0 | yes |
| Judge sanity check | >= 14 of 16 | 16 of 16 | yes |
| Answered questions cite a top-3 doc with grounded figures | all | 13 of 13 | yes |

## Part D — spec D-support-assistant v2, local Qwen backend (2026-12-14)

Red first: `pytest tests/test_part_d_qwen.py -q` before the Qwen code existed:
```
17 failed in 3.80s
```

After implementation, `pytest -m "part_c or part_d or foundation or security" -q`:
```
167 passed, 40 deselected in 7.01s
```

Stub backend unchanged: `PYTHONPATH=. python scripts/partD_assistant_eval.py --backend stub` (report byte-identical across two runs):
```
wrote reports/partD_support_assistant.md | judge sanity 16/16 | attacks blocked 12/12 | PII leaks 0
triage acc=0.9458 | Hit@3=0.6250 MRR=0.6042 | threshold=0.1591
```

Qwen backend without Ollama running fails loudly (REQ-D-18, REQ-D-21):
```
$ PYTHONPATH=. python scripts/partD_assistant_eval.py --backend qwen   # OLLAMA_URL unset
error: OLLAMA_URL is not set; copy it from .env.example
$ OLLAMA_URL=<non-loopback address> PYTHONPATH=. python scripts/partD_build_index.py --backend qwen
error: OLLAMA_URL must point to this machine (localhost, 127.0.0.1 or ::1)
$ OLLAMA_URL=<loopback, nothing listening> PYTHONPATH=. python scripts/partD_assistant_eval.py --backend qwen
error: Ollama is not reachable at OLLAMA_URL; open the Ollama app and try again (ConnectError)
```

Plumbing check only: both Qwen scripts ran end to end against a local fake Ollama server that answers with the stub
(so its numbers equal the stub's and are not Qwen results). Real Qwen numbers: pending a run on the user's machine
with `ollama pull qwen3:1.7b` and `ollama pull qwen3-embedding:0.6b`.

`check_specs` → `specs: OK`; `check_repo_policy` → `repo policy: OK`; bandit medium/high findings: 0.
