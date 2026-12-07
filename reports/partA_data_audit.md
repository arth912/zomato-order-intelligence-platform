# Part A — Data audit

All statistics below are learned on the **training set only**; the test set is only used to apply fences and imputation values learned from training.

## Cleaning log

| step | rows | missing |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| 5 flag outliers (train / test flagged) | 9568 / 2392 | 124 / 30 flagged |
| 6 impute (train medians/mode) | 9568 / 2392 | 0 |

Cleaned row count: **11960**. Split: 9568 train / 2392 test (80/20, seed 42, stratified on cancelled).

## Merge check

Merged with `indicator="_merge_restaurant"` and `indicator="_merge_customer"`; no `left_only` rows.

### Mean delivery time, orders and cancellation rate by city and weather

| city | weather | mean_delivery | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Percent of orders with delivery_time_min above 60, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

NumPy recomputation (masks and axis operations) agrees with pandas: max absolute difference = 1.421e-14.

## Skewness (train)

| variable | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

## Top 3 features correlated with delivery_time_min

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

## Data quality

| dimension | defect found | affected rows | fixed by |
|---|---|---|---|
| accuracy | impossible item counts (0) and negative distances | 40 | step 4 |
| completeness | missing distance/prep/rider_load and text NA weather | 1440 | steps 2 and imputation |
| consistency | two date formats, city spelling/case, order values as text | 5038 | steps 2 and 3 |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future | 0 | none needed |

## Hypothesis tests (alpha = 0.05)

### 1. Clear vs rain delivery time (Mann-Whitney U)

- H0: Mean delivery time is the same in clear and rain weather.
- H1: Mean delivery time differs between clear and rain weather.
- Test statistic: 89128.5000
- p-value: 3.996e-15
- Significance level: 0.05
- Decision: Reject H0: rain changes delivery time, so the ETA must account for weather.
- Note: Shapiro-Wilk p: clear=2.175e-09, rain=9.232e-06; normal=False, so Mann-Whitney U was used.

### 2. Delivery time across five cities (Kruskal-Wallis)

- H0: All five cities have the same mean delivery time.
- H1: At least one city has a different mean delivery time.
- Test statistic: 2.9936
- p-value: 0.5589
- Significance level: 0.05
- Decision: Fail to reject H0: cities look alike, one ETA policy is enough for now.
- Note: Test chosen from the step-1 normality result (Kruskal-Wallis).

### 3. Payment mode vs cancellation (chi-square independence)

- H0: payment_mode and cancelled are independent.
- H1: payment_mode and cancelled are associated.
- Test statistic: 182.2249
- p-value: 2.917e-39
- Significance level: 0.05
- Decision: Reject H0: payment mode is associated with cancellation, which suggests targeting cash-on-delivery checks.
- Note: dof=3. Association is not causation: other factors such as order size or distance may drive both.

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.2690 | 126.7310 |
| cod | 1701.8585 | 119.1415 |
| upi | 4577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

### 4. 95% confidence interval of mean delivery time

- H0: (estimation) true mean equals the sample mean
- H1: (estimation) interval brackets the true mean
- Test statistic: 53.9166
- p-value: nan
- Significance level: 0.05
- Decision: We estimate the mean delivery time at 53.62 to 54.21 minutes.
- Note: A 95% interval means that if we repeated the sampling many times, about 95% of such intervals would contain the true mean; it is not a 95% probability for this one interval.

Type I error for test 1: concluding rain changes delivery time when it does not (we would wrongly pad ETAs). Type II error: missing a real rain effect (we would show ETAs that are too optimistic in rain).
