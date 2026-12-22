
# Refund Risk Model Registry

## 1. Model Versions

| Version | Model | Cross-validation ROC-AUC | Purpose |
|---|---|---:|---|
| v1 | Initial Logistic Regression | 0.7729 | Initial model |
| v2 | Tuned champion Logistic Regression | 0.7729 | Selected champion model |

## 2. Model Selection

Three algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Five-fold stratified cross-validation using ROC-AUC was used to compare models.

Logistic Regression achieved the highest mean CV ROC-AUC of 0.7729 and was selected as the champion model.

## 3. Hyperparameter Tuning

Random Forest was tuned using GridSearchCV.

Best parameters:
- n_estimators: 300
- max_depth: 8
- min_samples_leaf: 5

XGBoost was tuned using RandomizedSearchCV.

Best parameters:
- n_estimators: 100
- max_depth: 3
- learning_rate: 0.05
- subsample: 0.7
- colsample_bytree: 0.8
- min_child_weight: 5

## 4. Prediction Threshold

Selected threshold: 0.5

Business costs:
- False Positive: ₹15
- False Negative: ₹120

The selected threshold produced the lowest observed total cost of ₹5,805 among the four evaluated thresholds.

## 5. Model Files

- `models/model_logistic.pkl`: Initial Logistic Regression model.
- `models/model_random_forest.pkl`: Initial Random Forest model.
- `models/model_xgboost.pkl`: Initial XGBoost model.
- `models/model_v2.pkl`: Selected champion model package.

## 6. Validation

Single-order and batch predictions were compared using 20 orders.

Maximum absolute probability difference: 1.11 × 10⁻¹⁶.

Required tolerance: 1 × 10⁻⁹.

Result: Passed.

## 7. Limitations

- Models were trained using synthetic data.
- Performance requires validation on representative real-world data.
- Tier-2 fairness metrics are based on only 18 actual positive cases in the test set.
- Actual delivery time may not be available at order placement, limiting early prediction use.
- The model should support human decision-making rather than automatically determine customer refunds.
