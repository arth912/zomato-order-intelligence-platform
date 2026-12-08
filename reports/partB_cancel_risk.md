# Part B, Stage 2 — Cancellation-risk classifier

## 1. Framing and imbalance

Positive class = `cancelled == 1` (about one order in fifteen). Costs: false negative INR 120, false positive INR 15.

| set | n | cancelled | rate |
|---|---|---|---|
| train | 9568 | 626 | 0.0654 |
| test | 2392 | 157 | 0.0656 |

A dummy classifier that always predicts 'never cancelled' scores accuracy **0.9344** on the test set; the no-skill precision-recall AUC equals the positive rate, **0.0656**. Accuracy rewards ignoring the rare class and ROC-AUC is dominated by the huge number of easy negatives, so both look good for a useless model; the PR-AUC focuses on how well the few positives are ranked and found.

## 2. Leakage audit

A plain logistic regression given `refund_issued` and `delivery_time_min` as extra features reaches test ROC-AUC **0.9980** (reporting figure) — far above any honest model, because refund_issued is 1 for every cancelled order and delivery time is only known after the fact. Both are removed and the leak-free feature set is used from here on.

| column | decision and reason |
|---|---|
| refund_issued | recorded after the order outcome; leaks cancelled |
| delivery_time_min | known only after delivery (and it is the Stage 1 target); unavailable at order time |
| prep_time_min | EXCLUDED: realised kitchen time is unknown when the order is placed |
| rider_load | KEPT: known from the dispatch system at order time |
| order_id, cancelled | identifier and target |

## 3. Logistic regression at threshold 0.5

| model | tn | fp | fn | tp | precision | recall | f1 |
|---|---|---|---|---|---|---|---|
| LR default | 2226 | 9 | 143 | 14 | 0.6087 | 0.0892 | 0.1556 |
| LR class_weight | 1676 | 559 | 43 | 114 | 0.1694 | 0.7261 | 0.2747 |

Class predictions versus probabilities for five test orders (default model):

| order_id | pred_class@0.5 | pred_proba | actual |
|---|---|---|---|
| 100376.0000 | 0.0000 | 0.0198 | 0.0000 |
| 105045.0000 | 0.0000 | 0.2510 | 0.0000 |
| 105272.0000 | 0.0000 | 0.0062 | 0.0000 |
| 104708.0000 | 0.0000 | 0.0052 | 0.0000 |
| 101619.0000 | 0.0000 | 0.4658 | 1.0000 |

Hand-computed precision, recall and F1 from the confusion-matrix cells equal the library values (asserted for both models).

## 4. Five approaches (stratified 5-fold, shuffle, random_state=42, same folds)

Pipelines are `imblearn.pipeline.Pipeline`; in (c) SMOTE sits as a step after preprocessing, so it only ever resamples the training part of each fold and never the validation fold or the test set. (e) uses scale_pos_weight = 14.28 (negatives / positives).

| approach | precision | recall | f1 | pr_auc | roc_auc | pr_auc_sd |
|---|---|---|---|---|---|---|
| a) LR default | 0.5042 | 0.0591 | 0.1052 | 0.2796 | 0.7905 | 0.0311 |
| b) LR class weights | 0.1554 | 0.6933 | 0.2538 | 0.2678 | 0.7883 | 0.0307 |
| c) LR + SMOTE (imblearn, train folds only) | 0.1538 | 0.6854 | 0.2512 | 0.2720 | 0.7864 | 0.0335 |
| d) Random forest class weights | 0.1747 | 0.5862 | 0.2689 | 0.2507 | 0.7739 | 0.0301 |
| e) XGBoost scale_pos_weight | 0.1741 | 0.6470 | 0.2743 | 0.2791 | 0.7812 | 0.0324 |

Best by mean cross-validated PR-AUC: **a) LR default**. The top two means differ by 0.0004, less than one fold standard deviation (0.0311): this is a near-tie, and the stated criterion still picks the best mean.

## 5. Decision tree and pruning

| tree | train_pr_auc | test_pr_auc |
|---|---|---|
| unpruned (no depth limit) | 1.0000 | 0.0809 |
| pruned (max_depth=4, min_samples_leaf=50) | 0.2072 | 0.2082 |

Pruning removes the memorised noise: the train-test gap shrinks sharply because the unpruned tree scores almost perfectly on training data but generalises poorly.

Root Gini by hand = 1 - sum(p_k^2) = 0.122292; library root impurity = 0.122292; assertion (tolerance 1e-9) passed.

Pruned tree rules:

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_sin <= -0.51
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_sin >  -0.51
|   |   |   |   |--- class: 0

```

## 6. Threshold by business cost

Sweep 0.05..0.95 step 0.01 on training out-of-fold probabilities of the chosen model; expected cost = (120 x FN + 15 x FP) / n x 1000. Lowest cost at threshold **0.12** (saved to models/cancel_threshold.json).

| threshold | cost_per_1000 |
|---|---|
| 0.0500 | 6727.1112 |
| 0.1500 | 5704.9540 |
| 0.2500 | 6366.5343 |
| 0.3500 | 6781.9816 |
| 0.4500 | 7266.4089 |
| 0.5500 | 7517.2450 |
| 0.6500 | 7764.9457 |
| 0.7500 | 7818.2483 |
| 0.8500 | 7838.6288 |
| 0.9500 | 7851.1706 |

Test-set results (threshold fixed beforehand):

| model | tn | fp | fn | tp | precision | recall | f1 | cost_per_1000_inr |
|---|---|---|---|---|---|---|---|---|
| chosen 0.12 | 1968 | 267 | 69 | 88 | 0.2479 | 0.5605 | 0.3438 | 5135.8696 |
| 0.50 | 2226 | 9 | 143 | 14 | 0.6087 | 0.0892 | 0.1556 | 7230.3512 |

Test PR-AUC of the chosen model: 0.3320.

## 7. SHAP explanations (XGBoost)

Global importance (mean |SHAP|, top 5):

| feature | mean_abs_shap |
|---|---|
| num__rider_load | 0.4696 |
| num__distance_km | 0.4685 |
| cat__payment_mode_cod | 0.4265 |
| num__order_value_inr | 0.4043 |
| num__promo_used | 0.2302 |

Additivity: base value + sum of SHAP values equals the model's raw margin (log-odds, `predict(X, output_margin=True)`) to within 1e-4 for all three orders — assertion passed.

| order | base_value | sum_shap | raw_margin | top3 |
|---|---|---|---|---|
| highest risk | 0.0821 | 2.9338 | 3.0159 | num__distance_km (+1.005); cat__weather_heavy_rain (+0.702); cat__payment_mode_cod (+0.531) |
| near median | 0.0821 | -1.0001 | -0.9180 | num__order_value_inr (-0.548); num__distance_km (-0.459); num__rider_load (+0.384) |
| lowest risk | 0.0821 | -4.2361 | -4.1540 | num__order_value_inr (-1.562); num__rider_load (-0.916); num__rating (-0.756) |

- **highest risk** (risk 0.953): the order's features overall raises cancellation risk versus a typical order; the biggest drivers are num__distance_km (+1.005); cat__weather_heavy_rain (+0.702); cat__payment_mode_cod (+0.531).
- **near median** (risk 0.285): the order's features overall lowers cancellation risk versus a typical order; the biggest drivers are num__order_value_inr (-0.548); num__distance_km (-0.459); num__rider_load (+0.384).
- **lowest risk** (risk 0.015): the order's features overall lowers cancellation risk versus a typical order; the biggest drivers are num__order_value_inr (-1.562); num__rider_load (-0.916); num__rating (-0.756).

## 8. Artefacts

`models/cancel_pipeline.joblib` (0.00 MB) starts with `build_features`; `models/cancel_threshold.json` stores the threshold.
