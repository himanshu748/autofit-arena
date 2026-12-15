# Autofit Arena report

Target: `Churn`. Metric: held-out balanced accuracy.

| rank | experiment | balanced acc. | ROC AUC | seconds | cost | idea |
|---:|---|---:|---:|---:|---:|---|
| 1 | `balance_probs` | 0.7870 | 0.8651 | 4.8 | 24515 | Enable probability balancing to address class imbalance |
| 2 | `numeric_interactions_balanced` | 0.7841 | 0.8655 | 4.9 | 24515 | Add numeric interaction features, enable probability balancing, increase estimators |
| 3 | `frequency_balanced` | 0.7830 | 0.8642 | 4.9 | 24515 | Apply frequency encoding transform, increase estimators, enable probability balancing |
| 4 | `drop_ids_balanced` | 0.7775 | 0.8643 | 14.5 | 24000 | Remove customerID column, enable probability balancing, moderate number of estimators |
| 5 | `baseline` | 0.7253 | 0.8651 | 6.5 | 24515 | native schema, default four-estimator TabPFN-4 configuration |

Best: `balance_probs` at 0.7870 balanced accuracy.
Baseline: 0.7253; delta +0.0616.
