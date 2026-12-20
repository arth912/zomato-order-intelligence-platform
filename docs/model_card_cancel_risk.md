# Model card — Cancellation risk
## Intended use
Flag orders likely to be cancelled so operations can confirm them proactively. Not for penalising customers.
## Training data
data/train.csv; leak-free features (no refund_issued, delivery_time_min, prep_time_min). Positive rate about 6.5%.
## Metrics
Threshold 0.12 (chosen by cost on training out-of-fold predictions): test precision 0.248, recall 0.561, cost INR 5136 per 1,000 orders.

| city | n | positives | selection_rate | tpr | fpr | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518.0000 | 33.0000 | 0.1506 | 0.4545 | 0.1299 | 0.1923 |
| Delhi | 450.0000 | 25.0000 | 0.1244 | 0.4800 | 0.1035 | 0.2143 |
| Hyderabad | 426.0000 | 29.0000 | 0.1526 | 0.6897 | 0.1134 | 0.3077 |
| Mumbai | 525.0000 | 29.0000 | 0.1829 | 0.6552 | 0.1552 | 0.1979 |
| Pune | 473.0000 | 41.0000 | 0.1268 | 0.5366 | 0.0880 | 0.3667 |
## Limitations
Few positives per city make segment metrics noisy; cash-on-delivery and heavy rain drive risk by construction of the synthetic data.
## Ethical considerations
Flagged customers must not receive worse service; the action is a confirmation, with human review for the high band. Selection ratio across cities: 0.68.

## Monitoring and fairness
Served by the Part E API at the saved threshold, behind release gates (PR-AUC at least 2 x prevalence; cost at
the threshold no higher than at 0.5). The flag rate is monitored against the training reference. The fairness
audit finds the largest gap by payment mode: cash-on-delivery orders get a much higher false-positive rate than
card, UPI or wallet orders. A what-if with per-payment-mode thresholds (chosen on training out-of-fold
probabilities) closes most of that gap at a higher cost per 1,000 orders; the served threshold is unchanged.
Because payment mode can act as a proxy for income, the score may only trigger soft actions. Details:
`reports/partE_serving_and_responsible_ai.md`.
