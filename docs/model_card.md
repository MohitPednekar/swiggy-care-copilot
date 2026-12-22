# Model Card – Swiggy Care Copilot

## 1. Model Overview

The Swiggy Care Copilot uses machine learning to estimate refund risk for food delivery orders.

The selected model is Logistic Regression (v2), trained using historical order data and evaluated against Random Forest and XGBoost alternatives.

## 2. Intended Use

- Estimate the likelihood of a refund request.
- Help customer-support teams prioritize potentially high-risk orders.
- Support operational analysis and customer-service decisions.

The model is intended as a decision-support tool, not an automatic refund rejection system.

## 3. Training Dataset

- Dataset: Synthetic Swiggy-style order dataset.
- Unique orders: 4,000.
- Input features: 12.
- Target variable: `refund_requested`.
- Random seed: 42.
- Train/test split: 80/20.
- Cross-validation: Stratified 5-fold.

The dataset is synthetic and does not represent actual Swiggy customer records.

## 4. Selected Model

**Algorithm:** Logistic Regression with balanced class weights.

**Model version:** v2.

**Decision threshold:** 0.50.

The model was selected because it achieved the highest cross-validation ROC-AUC among the evaluated baseline models.

## 5. Model Performance

| Metric | Logistic Regression |
|---|---:|
| Cross-validation ROC-AUC | 0.7729 |
| Test accuracy | 0.7438 |
| Test precision | 0.2479 |
| Test recall | 0.6941 |
| Test F1-score | 0.3653 |
| Test ROC-AUC | 0.7994 |

The dataset contains an imbalanced target variable, so accuracy alone is insufficient for evaluating performance.

## 6. Feature Information

The model uses these 12 features:

1. order_hour
2. items_count
3. order_value_inr
4. delivery_distance_km
5. promised_eta_min
6. actual_delivery_min
7. restaurant_rating
8. customer_age
9. customer_tenure_days
10. orders_last_90d
11. avg_order_value_inr
12. segment

Actual delivery time was among the strongest predictors in the model analysis.

## 7. Limitations

- Training data is synthetic.
- Model performance may not generalize to real-world orders.
- Refund behavior may change over time.
- Prediction probabilities are not guaranteed real-world probabilities.
- A high-risk prediction does not establish customer misuse or fraud.
- The model may perform differently across customer groups.
- The model does not establish causation between features and refund requests.

## 8. Responsible Use

- Predictions should support human review.
- Customers should not be denied refunds solely because of a model score.
- Model performance should be monitored across relevant groups.
- Sensitive personal information should not be used unnecessarily.
- Predictions should be explained in the context of model limitations.

## 9. Reproducibility

The model can be reproduced using the scripts in `src/`.

The fixed random seed is 42.

The trained model is stored in the `models/` directory.

See the project README for complete setup and reproduction commands.
