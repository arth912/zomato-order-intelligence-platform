# Part C: Customer intelligence — segmentation, anomaly detection, recommender (12 marks)
Spec-ID: C-customer-intelligence        Version: 2        Status: Approved
Supersedes: v1
Brief: Part C (Stages 1–3)

## What changed / why
v1 is Verified with wide margins, but a review on 2026-12-18 found four honesty gaps in the report:
(1) it says city is "better used afterwards to size each segment per market" without showing that table;
(2) it gives no uncertainty: anomaly test F1 = 1.000 rests on 26 positives, and RMSE and Hit@5 are single numbers;
(3) Hit@5 has only a popularity baseline, no random-ranking reference;
(4) ALS chooses factors=2, the smallest value in the grid, without an explanation (with weighted-λ 1.0 every
factor count gives the same validation RMSE). v2 keeps REQ-C-1..11, every choice and every headline number
unchanged, and adds REQ-C-12..14 to the report. Nothing new is chosen on the test set.

## Intent
Three unsupervised / ranking tasks on the synthetic data: group customers into actionable segments,
detect abnormal baskets in the order stream, and predict restaurant ratings for a sparse rating panel.
Every figure is re-runnable from `scripts/partC_intelligence.py`; logic lives in `src/segmentation.py`,
`src/anomaly.py` and `src/recommender.py`. Seed 42 everywhere (generator keeps 2026).

## Requirements
Stage 1 (segmentation, `data/customers.csv`):
- REQ-C-1: Features are monthly_orders, avg_order_value_inr, promo_share, late_night_share, standardised with `StandardScaler` inside a Pipeline; customer_id and city are excluded (reason stated in the report).
- REQ-C-2: KMeans (n_init=10, random_state=42) is fitted for every K in 2..8; inertia and silhouette are reported per K; K is chosen by the highest silhouette and the elbow is discussed.
- REQ-C-3: Stability: the chosen K is refitted with five seeds (42..46) and the minimum pairwise adjusted Rand index is reported (target ≥ 0.90); agreement with Ward agglomerative clustering at the same K is reported as ARI.
- REQ-C-4: A profile table (size, share, mean of each feature in original units) gives each segment a business name and one suggested action; the fitted pipeline is saved to `models/segment_pipeline.joblib` (< 25 MB) and reloads to identical labels.
Stage 2 (anomaly detection, Part A `data/train.csv` / `data/test.csv`):
- REQ-C-5: Detectors use only items, order_value_inr and value_per_item (order_value_inr / items); all fitting, scaling and thresholds use the training set only; `data/anomaly_truth.csv` is used only to score, never to fit or choose.
- REQ-C-6: Three detectors are compared: (a) Part A's IQR flag `is_value_outlier`, (b) robust z-score (median/MAD, |z| > 3.5 on any feature), (c) IsolationForest (random_state=42, contamination fixed a priori at 0.01). Precision, recall and F1 against the truth are reported on train and test for each.
- REQ-C-7: Hand-computed precision/recall/F1 for the anomaly flags equal scikit-learn's (asserted in the script); the reported "anomaly F1" is the test F1 of the detector with the best train F1.
Stage 3 (recommender, `data/interactions.csv`):
- REQ-C-8: Shape, number of users/items and sparsity (≈ 0.918) are reported; ratings are split 80/20 at random (random_state=42) into train/test, and a further 20% of train is held out as validation for every choice of hyper-parameters.
- REQ-C-9: Models compared by RMSE: global mean, regularised user+item bias baseline (shrinkage λ in {1, 5, 10, 25, 50, 100}), and matrix factorisation by alternating least squares on mean-centred ratings (factors in {2, 4, 8, 16}, weighted-λ L2 in {0.05, 0.1, 0.3, 1.0}); every choice is made on validation RMSE, then the chosen model is refit on full train; predictions are clipped to 1..5 and unseen users/items get zero factors (global-mean fallback). Test RMSE is reported once per model.
- REQ-C-10: Top-5 unseen-restaurant recommendations are shown for three sample users (labelled User 1–3, no raw ids) with their cuisines, and Hit@5 on test ratings ≥ 4 is reported for MF vs a popularity baseline.
Reporting:
- REQ-C-11: `reports/partC_customer_intelligence.md` contains all tables above plus a short limitations section; the script prints one line "chosen K=<k> | anomaly F1=<f> | recommender RMSE=<r>".
Additions in v2 (reporting depth, no new choices):
- REQ-C-12: The report has a segment × city table (customer count per segment and city, and each city's share of each segment) computed from `data/customers.csv` with the saved segment pipeline; city is still not a clustering feature.
- REQ-C-13: Uncertainty is reported: exact Clopper–Pearson 95% intervals for the chosen anomaly detector's test precision and recall; percentile bootstrap 95% intervals (1,000 resamples of test ratings or test users, seed 42) for the test RMSE of each recommender model and for Hit@5 of MF and the popularity baseline. Interval helpers are unit-tested (the interval contains the point estimate; same seed gives the same interval; Clopper–Pearson matches known values).
- REQ-C-14: Hit@5 is also reported for a random ranking of each user's unseen restaurants (the analytic expectation, so no seed is needed), and the report explains the factors=2 choice from the validation grid (the rating signal is a low-rank user × cuisine taste; the RMSE per factor count at the chosen λ is shown).

## Acceptance criteria
- `PYTHONPATH=. python scripts/partC_intelligence.py` runs end to end, writes the report and the segment pipeline, and prints the summary line.
- Chosen K has silhouette ≥ 0.30 and seed-stability ARI ≥ 0.90.
- Best anomaly detector test F1 ≥ 0.80; IsolationForest is never fitted on test rows.
- MF test RMSE is at least 20% below both the global-mean and the bias-baseline test RMSE (the bias baseline is not expected to beat the global mean here: ratings depend on a user×cuisine taste interaction, not on user or item offsets).
- v2: the headline numbers (chosen K, silhouette, ARIs, anomaly F1, every test RMSE, Hit@5) are identical to v1; the new tables and intervals are in the report.
- `pytest -m part_c` passes; `scripts/check_specs.py` and `scripts/check_repo_policy.py` pass.

## Test mapping
REQ-C-1..11 → `tests/test_part_c_intelligence.py`; REQ-C-12..14 → `tests/test_part_c_v2.py` (marker `part_c`). Unit tests use small synthetic frames
(known clusters, planted outliers, a tiny rating matrix); artefact tests check the report, the saved
pipeline and the script's train-only fitting.

## Security & data-protection notes
No raw customer_id, user_id or order_id appears in the report; sample users are labelled by position only.
`models/segment_pipeline.joblib` is loaded only from `models/`. The truth file is scoring-only data.

## Out of scope
Serving segments or recommendations through the API (Part E); real customer data.
