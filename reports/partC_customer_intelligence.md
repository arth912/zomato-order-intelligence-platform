# Part C — Customer intelligence

Spec: `specs/C-customer-intelligence.v2.md`. Re-run: `PYTHONPATH=. python scripts/partC_intelligence.py` (seed 42).

## Stage 1 — Customer segmentation

Data: `customers.csv`, 1,800 customers. Features: monthly_orders, avg_order_value_inr, promo_share, late_night_share, standardised with `StandardScaler` inside the saved Pipeline (the features are on very different scales: INR vs shares). `customer_id` is excluded because it is an identifier with no behavioural meaning; `city` is excluded because segments should describe behaviour, and city is better used afterwards to size each segment per market.

### K sweep (KMeans, n_init=10, random_state=42)

| k | inertia | silhouette |
|---|---|---|
| 2 | 3587.0425 | 0.5319 |
| 3 | 900.6426 | 0.7057 |
| 4 | 811.7905 | 0.4637 |
| 5 | 741.7513 | 0.2998 |
| 6 | 702.1487 | 0.2892 |
| 7 | 667.2131 | 0.2832 |
| 8 | 633.0723 | 0.1822 |

Chosen **K = 3** (highest silhouette, 0.706). Elbow: inertia falls by 2,686 from K=2 to K=3 but only 89 from K=3 to K=4 and less after, so the elbow and the silhouette agree on K=3.

### Stability

Refitting K=3 with seeds 42–46: minimum pairwise adjusted Rand index **1.0000** (target ≥ 0.90). Agreement with Ward agglomerative clustering at K=3: adjusted Rand index **1.0000**.

### Segment profiles (feature means in original units)

| segment | name | size | share | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|---|---|
| 0 | Premium late-night | 338 | 0.19 | 5.08 | 647.27 | 0.15 | 0.40 |
| 1 | Occasional light users | 842 | 0.47 | 3.06 | 280.62 | 0.10 | 0.05 |
| 2 | Frequent deal-seekers | 620 | 0.34 | 9.01 | 421.31 | 0.45 | 0.10 |

### Suggested action per segment

| segment | name | action |
|---|---|---|
| 0 | Premium late-night | Late-night premium menus and priority riders after 10 pm; no discounts needed |
| 1 | Occasional light users | Re-activation nudges with a small first-order-of-the-month incentive |
| 2 | Frequent deal-seekers | Loyalty/subscription offer to replace per-order promos and protect margin |

### Segment × city (customers, and the city's share of the segment)

Sizing only: city is not a clustering feature. Each cell is the customer count and that city's share of the segment, so a market team can see how many customers of each segment it serves.

| segment | name | Bengaluru | Delhi | Hyderabad | Mumbai | Pune |
|---|---|---|---|---|---|---|
| 0 | Premium late-night | 67 (20%) | 60 (18%) | 69 (20%) | 75 (22%) | 67 (20%) |
| 1 | Occasional light users | 163 (19%) | 158 (19%) | 170 (20%) | 183 (22%) | 168 (20%) |
| 2 | Frequent deal-seekers | 130 (21%) | 131 (21%) | 89 (14%) | 138 (22%) | 132 (21%) |

Segment mix does not differ by city (chi-square test of independence on the counts above, chi-square p=0.25); each market holds roughly a fifth of every segment, so one playbook per segment fits all 5 cities.

Saved pipeline: `models/segment_pipeline.joblib`; reloaded and re-predicted all 1,800 customers with identical labels (assertion passed).

## Stage 2 — Anomaly detection (abnormal baskets)

Data: Part A `train.csv` (9,568 rows, 94 true anomalies) and `test.csv` (2,392 rows, 26 true anomalies). Features: items, order_value_inr, value_per_item (value divided by items; undefined when items is 0 or missing, then filled with the train median for IsolationForest). Medians, MADs, fill values and the IsolationForest are fitted on train only; contamination 0.01 is fixed a priori (about 1% of orders), not tuned. `anomaly_truth.csv` is read only to score the flags.

| detector | split | flagged | tp | fp | fn | precision | recall | f1 |
|---|---|---|---|---|---|---|---|---|
| a) IQR flag (Part A) | train | 124 | 94 | 30 | 0 | 0.7581 | 1.0000 | 0.8624 |
| a) IQR flag (Part A) | test | 30 | 26 | 4 | 0 | 0.8667 | 1.0000 | 0.9286 |
| b) robust z (median/MAD, abs z > 3.5) | train | 99 | 94 | 5 | 0 | 0.9495 | 1.0000 | 0.9741 |
| b) robust z (median/MAD, abs z > 3.5) | test | 26 | 26 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| c) IsolationForest (contamination 0.01) | train | 96 | 94 | 2 | 0 | 0.9792 | 1.0000 | 0.9895 |
| c) IsolationForest (contamination 0.01) | test | 26 | 26 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

Hand-computed precision, recall and F1 equal scikit-learn's for every row (asserted in the script).

Detector chosen by **train** F1: c) IsolationForest (contamination 0.01). **anomaly F1 (test): 1.0000**.

Uncertainty (exact Clopper–Pearson 95% intervals, test set): precision 26/26 = 1.000, 95% CI [0.868, 1.000]; recall 26/26 = 1.000, 95% CI [0.868, 1.000]. With only 26 true anomalies in test, a perfect score is compatible with a true precision or recall as low as 0.87; a bootstrap would give the degenerate interval [1, 1].

Reading: the IQR fence on order value catches every injected basket but also flags legitimately large, high-tier orders (false positives). The robust z-score adds items and value per item, and IsolationForest looks at the joint shape of the three features; both cut the false positives.

## Stage 3 — Restaurant recommender

Data: `interactions.csv`, 19,694 ratings, 2,996 users × 80 restaurants, sparsity **0.9178** (users here are a separate rating panel, not `customers.csv`). Split: 80/20 train/test (random_state=42); 20% of train held out as validation for every hyper-parameter choice; chosen models refit on full train (15,755 ratings). 10 test ratings belong to users unseen in train and get the global-mean fallback.

### Validation: bias-baseline shrinkage

| lam | val_rmse |
|---|---|
| 1 | 1.2644 |
| 5 | 1.1999 |
| 10 | 1.1844 |
| 25 | 1.1755 |
| 50 | 1.1731 |
| 100 | 1.1720 |

### Validation: ALS factors × regularisation

| factors | reg | val_rmse |
|---|---|---|
| 2 | 0.0500 | 0.7511 |
| 2 | 0.1000 | 0.7409 |
| 2 | 0.3000 | 0.7961 |
| 2 | 1.0000 | 1.1704 |
| 4 | 0.0500 | 0.8401 |
| 4 | 0.1000 | 0.7921 |
| 4 | 0.3000 | 0.7995 |
| 4 | 1.0000 | 1.1704 |
| 8 | 0.0500 | 0.8523 |
| 8 | 0.1000 | 0.8057 |
| 8 | 0.3000 | 0.8024 |
| 8 | 1.0000 | 1.1704 |
| 16 | 0.0500 | 0.8324 |
| 16 | 0.1000 | 0.8111 |
| 16 | 0.3000 | 0.8039 |
| 16 | 1.0000 | 1.1704 |

Chosen ALS: factors=2, reg=0.1 (validation RMSE 0.7409).

### Why factors=2

Validation RMSE by factor count at reg=0.1:

| factors | val_rmse |
|---|---|
| 2 | 0.7409 |
| 4 | 0.7921 |
| 8 | 0.8057 |
| 16 | 0.8111 |

The smallest factor count wins, and it matches how the panel is generated (`data/generate_data.py`): each user belongs to one of three taste groups of roughly equal size and rates a restaurant high when its cuisine belongs to that group. That taste matrix (3×3 identity) has rank 3, but ALS models ratings after subtracting the global mean, and the identity minus the constant 1/3 has rank 2 (exactly for equal-size groups, almost exactly for the generator's random group sizes), so 2 factors is the true rank of the centred signal; extra factors only fit noise in a panel this sparse. At reg=1.0 the penalty shrinks every factor to zero and all factor counts give the same validation RMSE (1.1704 for every count), which is why that row is flat. The grid is the one fixed in spec C v1; it was not widened after seeing this, so the choice stays a validation choice.

### Test RMSE (reported once per model)

| model | test_rmse | 95% CI |
|---|---|---|
| global mean | 1.1751 | [1.1571, 1.1946] |
| bias baseline (λ=100) | 1.1775 | [1.1597, 1.1967] |
| ALS (factors=2, reg=0.1) | 0.7102 | [0.6950, 0.7259] |

95% CI: percentile bootstrap over test ratings (1,000 resamples, seed 42); the models are not refitted.

**recommender RMSE (ALS, test): 0.7102**, 39.6% below the global mean. The bias baseline does not beat the global mean: ratings are driven by a user × cuisine taste interaction, so per-user and per-restaurant offsets carry almost no signal, while low-rank factors capture the taste groups.

### Ranking quality

| model | Hit@5 | 95% CI |
|---|---|---|
| random ranking (expected) | 0.0822 | analytic |
| popularity (most ratings ≥ 4) | 0.0642 | [0.049, 0.079] |
| ALS | 0.2332 | [0.207, 0.260] |

Hit@5 = share of test users with at least one test rating ≥ 4 whose liked restaurant appears in their top-5 unseen recommendations (users unseen in train excluded). The random ranking row is the exact expected Hit@5 of picking 5 of each user's unseen restaurants at random. 95% CI: percentile bootstrap over test users (1,000 resamples, seed 42).

ALS is 2.8× the random reference. The popularity baseline scores below random. Popularity carries no taste signal here: every cuisine has about the same share of ratings ≥ 4 (0.316–0.345), and popularity's top 5 span all 3 taste groups (North Indian, Pizza, Chinese, Biryani, Chinese). It falls below random through a selection effect of the random split: ranking by train counts of ratings ≥ 4 picks restaurants whose liked ratings fell mostly into train, so only 10%–16% of the top 5's liked ratings are left in test, against 20% over all restaurants. Personal taste, not overall popularity, drives the ratings here.

### Example recommendations (sample users, labelled by position only)

| user | train ratings | cuisines rated ≥ 4 in train | top-5 recommended cuisines |
|---|---|---|---|
| User 1 | 8 | North Indian, South Indian | South Indian, South Indian, North Indian, South Indian, South Indian |
| User 2 | 8 | Biryani | Biryani, Chinese, Chinese, Chinese, Biryani |
| User 3 | 10 | South Indian | South Indian, North Indian, South Indian, North Indian, South Indian |

## Limitations

- All data is synthetic with planted structure (three customer segments, injected baskets, three taste groups), so the high scores show the methods recover planted signal, not that they would match on real orders.
- Anomaly truth covers only one kind of anomaly (very large baskets); fraud or promo abuse would need other features.
- Segment names and actions are rule-based summaries of the profile table, to be validated with the business.
- The recommender ignores context (time, city, price) and cold-start users only get the global mean.
- `models/segment_pipeline.joblib` must only ever be loaded from the repository's `models/` folder.
