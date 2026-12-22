# Model Monitoring and Retraining Plan

## 1. Objective

Monitor the refund-risk prediction model to identify performance degradation, data-quality problems and changes in customer behavior.

## 2. Monitoring Metrics

| Area | Metric | Purpose |
|---|---|---|
| Prediction performance | ROC-AUC | Measure ranking ability |
| Classification | Precision | Measure positive prediction reliability |
| Classification | Recall | Measure refund-request detection |
| Classification | F1-score | Balance precision and recall |
| Data quality | Missing values | Identify incomplete inputs |
| Data quality | Feature distributions | Identify unexpected changes |
| Data drift | Population Stability Index (PSI) | Compare feature distributions |
| Operational | Prediction latency | Monitor API responsiveness |
| Operational | API error rate | Identify service failures |

## 3. Monitoring Frequency

- Daily: API availability, error rates and missing-value checks.
- Weekly: Input feature distributions and prediction volume.
- Monthly: Model performance and fairness review when labelled outcomes are available.
- Quarterly: Review whether retraining is required.

These are proposed monitoring intervals, not results from a deployed monitoring service.

## 4. Data Drift

Data drift occurs when the distribution of incoming data changes compared with the training dataset.

Examples include:

- Changes in average order value.
- Changes in delivery distances.
- Changes in delivery delays.
- Changes in customer membership distribution.

PSI can be used to compare historical and current feature distributions.

Suggested investigation thresholds:

- PSI below 0.10: Generally low drift.
- PSI from 0.10 to 0.25: Investigate changes.
- PSI above 0.25: Significant drift requiring review.

These thresholds are monitoring guidelines, not validated project-specific alert boundaries.

## 5. Model Performance Monitoring

Once actual refund outcomes become available, calculate:

- ROC-AUC
- Precision
- Recall
- F1-score
- Confusion matrix

Compare new results with the original validation results.

Do not rely on prediction scores alone to evaluate model quality.

## 6. Retraining Strategy

1. Collect new, appropriately authorized order data.
2. Validate data quality and target labels.
3. Re-run preprocessing and feature engineering.
4. Train Logistic Regression, Random Forest and XGBoost.
5. Evaluate models using stratified cross-validation.
6. Compare performance with the existing champion model.
7. Perform fairness and error analysis.
8. Register the new model version.
9. Deploy only after validation and human approval.

## 7. Rollback Strategy

Keep the previous validated model artifact.

If a new model causes unacceptable performance or operational problems:

- Stop the new model deployment.
- Restore the previous validated version.
- Investigate the issue.
- Document the decision.

## 8. Current Implementation Status

The project includes:

- A trained refund-risk model.
- Versioned model loading.
- Batch prediction functionality.
- Local API health endpoint.
- Performance benchmark.

Automated production monitoring, scheduled retraining and deployment rollback are proposed future improvements, not currently implemented features.