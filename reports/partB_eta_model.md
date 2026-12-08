# Part B, Stage 1 — Delivery-time (ETA) regression

## 1. Problem framing

Target `delivery_time_min` (minutes), regression, metric RMSE (minutes). Baseline: predict the training mean for every order.
Baseline test RMSE (reporting figure, not used for any choice): **14.750** min. Success criterion: final test RMSE at least 30% below the baseline, i.e. at most 10.325 min.
FINAL model (`lasso_grid`) test RMSE **5.582** min, a reduction of **62.2%** — criterion met. Source: the FINAL row of experiments/experiment_log.csv.

## 2. Features and leakage register

`build_features(df, freq_counts)` is the first pipeline step via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. It joins restaurants.csv, extracts hour and a peak flag (19-21), encodes hour with sine/cosine, frequency-encodes restaurant_id from training counts (computed once on the training set; the counts use no target), and adds the interaction `distance_km x rain` and a binned distance. Imputation, scaling and one-hot are fitted on training data only inside the pipeline.

| column | decision and reason |
|---|---|
| order_id | identifier, no signal and would let a model memorise rows |
| customer_id | identifier; not used as a feature (high-cardinality, privacy) |
| cancelled | outcome known only after the order; also the Stage 2 target |
| refund_issued | recorded after the order outcome (leaks cancelled) |
| delivery_time_min | the target itself |
| prep_time_min | EXCLUDED: realised kitchen time is not known when the estimate is shown; restaurant avg_prep_min is used instead |
| rider_load | KEPT: known from the dispatch system when the estimate is computed |
| order_ts | kept only as hour, sin/cos of hour and a peak flag |

Linear-family models use `OneHotEncoder(drop="first", handle_unknown="ignore")`. Design matrix rank with intercept: **30** vs columns **30** (full column rank: True).

## 3. Linear and KNN

5-fold CV (shuffle, seed 42) mean RMSE per k:

| k | cv_rmse |
|---|---|
| k=3 | 8.1197 |
| k=5 | 7.6923 |
| k=7 | 7.5319 |
| k=9 | 7.4477 |
| k=11 | 7.4312 |
| k=13 | 7.4140 |
| k=15 | 7.4123 |
| k=17 | 7.4176 |
| k=19 | 7.4339 |
| k=21 | 7.4420 |
| k=23 | 7.4596 |
| k=25 | 7.4773 |
| k=27 | 7.4908 |
| k=29 | 7.5050 |
| k=31 | 7.5188 |

Best k = 15.

Three largest linear coefficients (standardised numeric features: minutes per 1 SD; one-hot dummies: difference from the dropped baseline category):

| feature | coefficient |
|---|---|
| cat__weather_heavy_rain | 14.0409 |
| num__distance_km | 11.2146 |
| cat__weather_rain | 5.9753 |

## 4. Regularisation (10 log-spaced strengths, 1e-3 to 1e2)

| model | best_alpha | cv_rmse |
|---|---|---|
| Ridge | 0.5995 | 5.4176 |
| Lasso | 0.0129 | 5.4147 |
| ElasticNet | 0.0010 | 5.4175 |

Lasso sets **11** coefficients exactly to zero: num__items, num__hour_sin, num__restaurant_freq, num__rating, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_North Indian, cat__cuisine_Pizza (a zeroed dummy means no different from its baseline category). Lasso's L1 penalty has a corner at zero so the optimum can sit exactly on an axis; Ridge's squared penalty shrinks smoothly and never reaches exactly zero.

## 5. Tree ensembles

ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`, used for every val_rmse. Random forest (200 trees, min_samples_leaf=10): OOB R² **0.8353** vs validation R² **0.8331** (test R² 0.8291, reporting only). XGBoost early stopping on the same validation split: best iteration **141**.

Top 5 by impurity importance:

| feature | importance |
|---|---|
| num__distance_km | 0.6932 |
| num__avg_prep_min | 0.1280 |
| num__dist_x_rain | 0.0578 |
| num__rider_load | 0.0267 |
| num__is_peak | 0.0233 |

Top 5 by permutation importance (validation split):

| feature | importance |
|---|---|
| num__distance_km | 1.0369 |
| num__avg_prep_min | 0.2006 |
| num__dist_x_rain | 0.0907 |
| num__rider_load | 0.0394 |
| num__is_peak | 0.0388 |

They may disagree because impurity importance favours features with many split points and is computed on training data, while permutation importance measures the loss in validation accuracy and splits credit among correlated features.

## 6. Tuning and experiment log

Exhaustive grid search: Ridge/Lasso/ElasticNet alphas. Randomised search: XGBoost, 24 sampled configurations. No `early_stopping_rounds` is used inside any cross-validated estimator. `experiments/experiment_log.csv` has 23 rows; `data_version` is the SHA-256 of data/train.csv (`00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`).

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse |
|---|---|---|---|---|---|
| lin | LinearRegression | 5.4176 | 0.1677 | 5.4170 | nan |
| knn_k3 | KNeighborsRegressor | 8.1197 | 0.1884 | 8.0968 | nan |
| knn_k5 | KNeighborsRegressor | 7.6923 | 0.2168 | 7.5179 | nan |
| knn_k7 | KNeighborsRegressor | 7.5319 | 0.2415 | 7.3969 | nan |
| knn_k9 | KNeighborsRegressor | 7.4477 | 0.2236 | 7.3328 | nan |
| knn_k11 | KNeighborsRegressor | 7.4312 | 0.2218 | 7.2932 | nan |
| knn_k13 | KNeighborsRegressor | 7.4140 | 0.2244 | 7.2620 | nan |
| knn_k15 | KNeighborsRegressor | 7.4123 | 0.2309 | 7.2496 | nan |
| knn_k17 | KNeighborsRegressor | 7.4176 | 0.2251 | 7.2552 | nan |
| knn_k19 | KNeighborsRegressor | 7.4339 | 0.2250 | 7.2694 | nan |
| knn_k21 | KNeighborsRegressor | 7.4420 | 0.2251 | 7.2783 | nan |
| knn_k23 | KNeighborsRegressor | 7.4596 | 0.2189 | 7.3102 | nan |
| knn_k25 | KNeighborsRegressor | 7.4773 | 0.2149 | 7.3552 | nan |
| knn_k27 | KNeighborsRegressor | 7.4908 | 0.2186 | 7.3595 | nan |
| knn_k29 | KNeighborsRegressor | 7.5050 | 0.2224 | 7.3681 | nan |
| knn_k31 | KNeighborsRegressor | 7.5188 | 0.2296 | 7.3793 | nan |
| ridge_grid | Ridge | 5.4176 | 0.1677 | 5.4166 | nan |
| lasso_grid | Lasso | 5.4147 | 0.1684 | 5.4090 | nan |
| elasticnet_grid | ElasticNet | 5.4175 | 0.1678 | 5.4142 | nan |
| rf | RandomForestRegressor | 5.8921 | 0.1565 | 5.8447 | nan |
| xgb_random | XGBRegressor | 5.5019 | 0.1812 | 5.4810 | nan |
| xgb_early_stop_n | XGBRegressor | 5.5643 | 0.1636 | 5.5334 | nan |
| FINAL | Lasso | 5.4147 | 0.1684 | 5.4090 | 5.5819 |

## 7. Residuals and segments (test set)

Residual (actual minus predicted): mean 0.008, std 5.583.

By city:

| city | rmse | n |
|---|---|---|
| Bengaluru | 5.2801 | 518 |
| Delhi | 5.4828 | 450 |
| Hyderabad | 5.4359 | 426 |
| Mumbai | 5.4222 | 525 |
| Pune | 6.2601 | 473 |

By distance band (short < 2 km, medium 2-5 km, long >= 5 km; rows with missing distance reported separately):

| d | rmse | res_std | n |
|---|---|---|---|
| short (<2 km) | 4.1937 | 4.1976 | 535 |
| medium (2-5 km) | 4.7736 | 4.7758 | 1076 |
| long (>=5 km) | 5.6872 | 5.6880 | 690 |
| distance missing | 14.1740 | 14.1587 | 91 |

Error spread widens with distance in our bands (residual SD short 4.20 vs long 5.69). Customers should therefore see a range (for example 38-46 min) rather than a single number for long distances.

In plain terms: a typical estimate is off by about 4.1 minutes (MAE) and RMSE is 5.6 minutes. Limitations: the model is least reliable for long-distance orders and orders with missing distance; it ignores real-time traffic and the realised kitchen delay.

## 8. Artefact

`models/eta_pipeline.joblib`, 0.00 MB (< 25 MB), SHA-256 `5e07c14dfc142f0fa567be9d14f34a760404664538ff110c8af33cec8e45e162`. Never load a model file from an untrusted source: joblib/pickle files can execute code when loaded.
