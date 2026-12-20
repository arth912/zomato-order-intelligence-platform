# Model card — ETA regression
## Intended use
Show customers a delivery-time estimate at order time. Not for staffing decisions about individual riders.
## Training data
data/train.csv (9568 synthetic orders, seed-2026 generator); features from `src/features.py` (prep_time_min excluded, rider_load kept).
## Metrics
FINAL test RMSE 5.58 min, MAE 4.15, R2 0.857 (model: refit of lasso_grid on all training data).

| city | rmse |
|---|---|
| Bengaluru | 5.2801 |
| Delhi | 5.4828 |
| Hyderabad | 5.4359 |
| Mumbai | 5.4222 |
| Pune | 6.2601 |
## Limitations
Least reliable for long distances and missing distance; no live traffic. Trained on 120 days of synthetic data.
## Ethical considerations
No personal attributes are used. Over-optimistic ETAs erode trust; show a range for long distances.

## Monitoring and fairness
Served by the Part E API behind release gates (ETA RMSE must stay at or below 0.70 x the train-mean baseline).
The prediction log feeds latency, input-missingness and PSI drift checks; the monsoon (S1) and long-haul (S2)
scenarios are the main drift risks for this model. ETA error by city is reported there: Pune has the highest
RMSE and a small positive bias (ETA slightly too long). Details and the retrain rule:
`reports/partE_serving_and_responsible_ai.md`.
