# Part A: Data foundation and statistical audit (10 marks)
Spec-ID: A-data-foundation        Version: 1        Status: Verified
Supersedes: none
Brief: Part A

## Intent
Turn dirty `orders.csv` into audited, split, documented datasets consumed by Parts B–E.

## Requirements
- REQ-A-1: `data/generate_data.py` is the brief's script unchanged; running it writes 6 CSV + 2 JSON files and is deterministic (seed 2026).
- REQ-A-2: `clean_orders(df)` applies steps in order: dedupe (12,400→12,000), standardise strings (NA→missing, +240 missing), fix types, drop impossible rows (→11,960); logs rows and missing cells after each step.
- REQ-A-3: Raw load uses `read_csv(..., keep_default_na=False, na_values=[""])`.
- REQ-A-4: Datetimes parse each format with its own explicit format string; never `format="mixed"`.
- REQ-A-5: Post-clean assertions: no duplicates; exactly five cities; items ≥ 1; distance > 0 where present; all `order_ts` in 2026-01-01..2026-04-30 23:59; `order_value_inr` numeric.
- REQ-A-6: Extreme baskets are not altered or removed in cleaning.
- REQ-A-7: 80/20 split, seed 42, stratified on `cancelled`; saved before any statistics; `train.csv`/`test.csv` keep missing values and include `is_value_outlier`.
- REQ-A-8: `flag_outliers` uses IQR fences (1.5×) from train only; flagged rows kept; counts per set reported.
- REQ-A-9: `impute_train_test` uses train medians/mode only; zero missing afterwards; writes `*_imputed.csv`.
- REQ-A-10: Merge with named indicators `_merge_restaurant`, `_merge_customer`; no `left_only` rows; no duplicated city column.
- REQ-A-11: NumPy per-city %>60 and 5×3 mean matrix match pandas within 1e-6 (max abs diff printed); no row loops.
- REQ-A-12: Report has skewness table (raw/log), top-3 correlations, 4-dimension data-quality table.
- REQ-A-13: Four hypothesis tests each report H0, H1, statistic, p, α=0.05, decision; chi-square shows observed and expected tables; 95% CI via 1.96·s/√n.
- REQ-A-14: README holds the orders.csv data dictionary and one line per other file.

## Acceptance criteria
Reference counts: rows 12,400/12,000/12,000/12,000/11,960; missing 1,245/1,200/1,440/1,440/1,437. Script prints cleaned row count 11,960. Test files are never used to fit any statistic.

## Test mapping
Tests in `tests/test_part_a_*.py` (marker `part_a`). Pure-function tests use small fixtures; reference-count tests run the real pipeline.

## Security & data-protection notes
Reports show aggregates only; no raw customer rows are printed beyond counts.

## Out of scope
Modelling (Part B).
