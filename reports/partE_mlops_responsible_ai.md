# Part E: serving, MLOps and responsible AI

Re-run: `PSEUDONYM_KEY=<key> PYTHONPATH=. python scripts/partE_mlops.py` (spec E v1). All data is synthetic.
The test set is used only to check fixed gate limits and to report; every threshold and bin edge comes from the training set.

## 1. Release gates

| name | passed | value | limit |
|---|---|---|---|
| files_present_and_small | yes | 0.0030 | < 25.0 MB each |
| eta_rmse_vs_baseline | yes | 0.3785 | RMSE / baseline RMSE <= 0.7 |
| cancel_pr_auc_vs_prevalence | yes | 5.0542 | PR-AUC / prevalence >= 2.0 |
| cost_at_threshold_vs_0_5 | yes | {'at_threshold': 5135.87, 'at_0_5': 7230.35} | cost at saved threshold <= cost at 0.5 |
| smoke_predictions | yes | [49.91, 59.0, 57.44, 37.51, 58.18] | finite, ETA in (5.0, 180.0) min |

All gates passed, so `models/manifest.json` was written with the SHA-256 of each model file. The API refuses to start if a file differs from the manifest. Served versions: eta `5e07c14dfc14`, cancel `835312e87fef`.

## 2. Serving latency

2392 sequential `/predict` calls through the FastAPI test client (after one warm-up call): p50 **23.8 ms**, p95 **27.4 ms** (limit 150 ms). The log's `latency_ms` covers model time only.

## 3. Monitoring (from the prediction log)

Reference flag rate (saved model on the training set, threshold 0.12): **0.144**; alert band 0.5x to 1.5x = [0.072, 0.216].

| window | count | errors | latency_p50_ms | latency_p95_ms | flag_rate | mean_eta | alerts |
|---|---|---|---|---|---|---|---|
| S0 | 2392 | 0 | 20.318 | 23.804 | 0.148 | 53.781 | none |
| S1 | 2392 | 0 | 20.246 | 23.249 | 0.245 | 58.052 | flag_rate: 0.245 outside [0.072, 0.216] |

Inputs with missing values in S0: none. The prediction log holds no request body and no raw identifier: restaurant ids are keyed HMAC pseudonyms.

## 4. Drift

PSI with training-decile bins (numeric) or training categories plus 'other' (categorical); stable < 0.1 <= watch < 0.2 <= alert. Numeric features also get a two-sample KS p-value.

### S0: test set as is

| feature | kind | psi | status | ks_p |
|---|---|---|---|---|
| items | numeric | 0.0007 | stable | 0.9996 |
| order_value_inr | numeric | 0.0017 | stable | 0.8861 |
| distance_km | numeric | 0.0033 | stable | 0.8566 |
| rider_load | numeric | 0.0011 | stable | 1.0000 |
| city | categorical | 0.0023 | stable | n/a |
| weather | categorical | 0.0006 | stable | n/a |
| payment_mode | categorical | 0.0012 | stable | n/a |
| promo_used | categorical | 0.0003 | stable | n/a |

### S1: monsoon: heavy_rain resampled to 40% of orders

| feature | kind | psi | status | ks_p |
|---|---|---|---|---|
| items | numeric | 0.0041 | stable | 0.8310 |
| order_value_inr | numeric | 0.0059 | stable | 0.2045 |
| distance_km | numeric | 0.0165 | stable | 0.0186 |
| rider_load | numeric | 0.0010 | stable | 1.0000 |
| city | categorical | 0.0119 | stable | n/a |
| weather | categorical | 0.6588 | alert | n/a |
| payment_mode | categorical | 0.0075 | stable | n/a |
| promo_used | categorical | 0.0004 | stable | n/a |

### S2: long-haul: orders over 5 km resampled to twice their share

| feature | kind | psi | status | ks_p |
|---|---|---|---|---|
| items | numeric | 0.0053 | stable | 0.9541 |
| order_value_inr | numeric | 0.0075 | stable | 0.7310 |
| distance_km | numeric | 0.3299 | alert | 1.9e-130 |
| rider_load | numeric | 0.0043 | stable | 0.4965 |
| city | categorical | 0.0055 | stable | n/a |
| weather | categorical | 0.0014 | stable | n/a |
| payment_mode | categorical | 0.0002 | stable | n/a |
| promo_used | categorical | 0.0004 | stable | n/a |

### S3: price inflation: order_value_inr x 1.25

| feature | kind | psi | status | ks_p |
|---|---|---|---|---|
| items | numeric | 0.0007 | stable | 0.9996 |
| order_value_inr | numeric | 0.1394 | watch | 4.7e-34 |
| distance_km | numeric | 0.0033 | stable | 0.8566 |
| rider_load | numeric | 0.0011 | stable | 1.0000 |
| city | categorical | 0.0023 | stable | n/a |
| weather | categorical | 0.0006 | stable | n/a |
| payment_mode | categorical | 0.0012 | stable | n/a |
| promo_used | categorical | 0.0003 | stable | n/a |

S0 and S1 were replayed through the API; drift recomputed from the S1 prediction log matches the data-frame PSI within **0.0000** (limit 0.01), so the log carries what monitoring needs.

Scenarios with an `alert` on the shifted feature: **2/3**.

PSI sensitivity to a uniform price rise (order_value_inr x multiplier vs training):

| multiplier | psi | status |
|---|---|---|
| 1.0500 | 0.0057 | stable |
| 1.1000 | 0.0251 | stable |
| 1.1500 | 0.0542 | stable |
| 1.2000 | 0.0982 | stable |
| 1.2500 | 0.1394 | watch |
| 1.3000 | 0.2033 | alert |
| 1.4000 | 0.3190 | alert |
| 1.5000 | 0.4345 | alert |

A moderate, uniform price rise moves PSI slowly: it crosses `alert` only at about +30%. The KS test on the same feature gives p = 4.7e-34 for S3, so the KS test catches what PSI rates only `watch`; both are kept.

Impact on model quality (resampling keeps real labels):

| scenario | eta_rmse | cancel_recall | flag_rate | cancel_rate |
|---|---|---|---|---|
| S0 | 5.583 | 0.561 | 0.148 | 0.066 |
| S1 | 5.457 | 0.696 | 0.245 | 0.094 |
| S2 | 5.445 | 0.700 | 0.219 | 0.095 |

**Retrain rule.** Retrain when any of the top-5 features (distance_km, weather, rider_load, payment_mode, order_value_inr) is in `alert` for two consecutive windows, or when the flag-rate alert fires for two windows; a single `watch` only triggers a look. Retraining goes back through the gates above before promotion.

## 5. Fairness

Cancellation model on the test set at the saved threshold 0.12. Groups with fewer than 20 positives are marked insufficient and left out of the TPR gap. Intervals are 95% percentile bootstrap intervals (1,000 resamples of orders, seed 42).

### By city

| group | n | positives | flag_rate | tpr | fpr | precision | insufficient |
|---|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.151 | 0.455 | 0.130 | 0.192 | no |
| Delhi | 450 | 25 | 0.124 | 0.480 | 0.104 | 0.214 | no |
| Hyderabad | 426 | 29 | 0.153 | 0.690 | 0.113 | 0.308 | no |
| Mumbai | 525 | 29 | 0.183 | 0.655 | 0.155 | 0.198 | no |
| Pune | 473 | 41 | 0.127 | 0.537 | 0.088 | 0.367 | no |

Gaps (max - min across groups; tpr, fpr, flag rate):

| metric | gap | ci_low | ci_high | groups_used |
|---|---|---|---|---|
| tpr | 0.235 | 0.125 | 0.520 | Bengaluru, Delhi, Hyderabad, Mumbai, Pune |
| fpr | 0.067 | 0.037 | 0.110 | Bengaluru, Delhi, Hyderabad, Mumbai, Pune |
| flag_rate | 0.058 | 0.032 | 0.108 | Bengaluru, Delhi, Hyderabad, Mumbai, Pune |

### By payment_mode

| group | n | positives | flag_rate | tpr | fpr | precision | insufficient |
|---|---|---|---|---|---|---|---|
| card | 466 | 23 | 0.107 | 0.478 | 0.088 | 0.220 | no |
| cod | 482 | 63 | 0.369 | 0.762 | 0.310 | 0.270 | no |
| upi | 1227 | 62 | 0.092 | 0.419 | 0.075 | 0.230 | no |
| wallet | 217 | 9 | 0.065 | 0.333 | 0.053 | 0.214 | yes |

Gaps (max - min across groups; tpr, fpr, flag rate):

| metric | gap | ci_low | ci_high | groups_used |
|---|---|---|---|---|
| tpr | 0.343 | 0.190 | 0.540 | card, cod, upi |
| fpr | 0.257 | 0.209 | 0.307 | card, cod, upi, wallet |
| flag_rate | 0.305 | 0.251 | 0.354 | card, cod, upi, wallet |

### ETA by city

| group | n | rmse | mean_signed_error |
|---|---|---|---|
| Bengaluru | 518 | 5.280 | -0.008 |
| Delhi | 450 | 5.483 | -0.157 |
| Hyderabad | 426 | 5.437 | 0.048 |
| Mumbai | 525 | 5.423 | -0.188 |
| Pune | 473 | 6.261 | 0.294 |

Mean signed error is prediction minus actual (positive = ETA too long).

Largest FPR gap: **0.257** by payment_mode. Cash-on-delivery orders are flagged far more often than wallet or UPI orders, including many that are not cancelled.

### Mitigation what-if (payment_mode thresholds)

One threshold per payment mode, each chosen on **training out-of-fold probabilities** (stratified 5-fold, seed 42) so the group's training FPR is closest to the overall training FPR (0.119). The saved model and threshold are unchanged; this is analysis only.

Thresholds: card 0.09, cod 0.23, upi 0.09, wallet 0.08

| | FPR gap (payment_mode) | 95% interval | test cost per 1,000 orders (INR) |
|---|---|---|---|
| before (single threshold 0.12) | 0.257 | 0.209 to 0.307 | 5136 |
| after (group thresholds) | 0.042 | 0.015 to 0.092 | 5412 |

| group | n | positives | flag_rate | tpr | fpr | precision | insufficient |
|---|---|---|---|---|---|---|---|
| card | 466 | 23 | 0.155 | 0.565 | 0.133 | 0.181 | no |
| cod | 482 | 63 | 0.166 | 0.556 | 0.107 | 0.438 | no |
| upi | 1227 | 62 | 0.139 | 0.484 | 0.120 | 0.176 | no |
| wallet | 217 | 9 | 0.106 | 0.444 | 0.091 | 0.174 | yes |

Equalising false-positive rates changes the cost by INR +276 per 1,000 orders. Whether that trade is worth it is a policy choice, not a modelling one.

## 6. Responsible use

**Intended use.** ETA estimates for customers and dispatch; cancellation risk only to trigger soft, reversible actions (a confirmation call or message, a small rider buffer). The risk score must never be used to refuse cash on delivery, cancel an order, raise a price or deny service to a customer.

**Human oversight.** Operations staff review the high-risk band before any contact; customers can always complete an order. Model changes pass the release gates and a person signs off the promotion.

**Payment mode is a proxy.** Cash on delivery drives risk in this data, but in real life it also tracks who lacks a card or bank account, so a risk score built on it can fall harder on lower-income customers. That is why the score only triggers soft actions, and why the what-if above is reported.

**Synthetic data.** Every figure comes from generated data (seed 2026) whose rules (rain, distance, cash on delivery) were written by hand; real behaviour, groups and gaps will differ.

**What monitoring would and would not catch.** It would catch shifts in the logged inputs, latency regressions and a flag rate that moves away from training. It would not catch: a change in the link between inputs and outcomes while inputs look stable (concept drift: that needs delayed labels), harm to groups the log does not record, small shifts below the PSI bands (see the price sweep), or misuse of the score downstream.

**Before any real deployment:** authentication, rate limiting, HTTPS, and a label feedback loop.
