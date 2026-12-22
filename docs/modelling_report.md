# Part B — Customer Segmentation and Refund Risk Modelling

## 1. Objective

The objective of Part B was to identify meaningful customer segments and develop a machine learning model to predict the likelihood of an order receiving a refund.

Three supervised learning algorithms were compared:

- Logistic Regression
- Random Forest
- XGBoost

The models were evaluated using stratified cross-validation and test-set metrics. Additional experiments covered hyperparameter tuning, prediction thresholds, feature importance, and fairness across city tiers.

## 2. Dataset and Target Variable

The modelling dataset contained 4,000 unique cleaned orders and 40 engineered features.

The target variable was the refund indicator:

- `1`: Order received a refund.
- `0`: Order did not receive a refund.

The dataset contained:

| Class | Number of orders |
|---|---:|
| No refund (0) | 3,573 |
| Refund (1) | 427 |
| Total | 4,000 |

The refund rate was approximately 10.68%, indicating class imbalance.

A stratified 80:20 train-test split was used:

| Dataset | Records |
|---|---:|
| Training | 3,200 |
| Testing | 800 |

Stratification was used to preserve the approximate class distribution in both sets.

## 3. Customer Segmentation

### 3.1 Methodology

K-Means clustering was applied to customer-level behavioural features.

The features were standardized before clustering so that variables with larger numerical scales would not dominate the distance calculation.

Different cluster counts from K=2 to K=6 were evaluated using silhouette scores.

### 3.2 Silhouette Score Comparison

| Number of clusters | Silhouette score |
|---|---:|
| K=2 | 0.5337 |
| K=3 | 0.7000 |
| K=4 | 0.5825 |
| K=5 | 0.5777 |
| K=6 | 0.4919 |

K=3 produced the highest silhouette score of approximately 0.7000 and was selected.

### 3.3 Customer Segment Profiles

The resulting clusters were interpreted using their customer-level characteristics.

| Segment | Customers | Average orders | Average order value (₹) | Average tenure (days) | Refund rate |
|---|---:|---:|---:|---:|---:|
| New/Occasional | 366 | 2.22 | 325.95 | 60.99 | 11.41% |
| Frequent | 412 | 14.01 | 278.58 | 704.57 | 9.90% |
| High-Value | 270 | 5.12 | 740.00 | 510.99 | 12.78% |

### 3.4 Interpretation

- New/Occasional Customers have fewer orders and shorter customer tenure.
- Frequent Customers have the highest average order frequency and the lowest observed refund rate.
- High-Value Customers have the highest average order value and the highest observed refund rate.

These are descriptive patterns. They do not establish that customer segment membership causes refund behaviour.

The segmentation output was saved for reuse by the modelling pipeline.

## 4. Supervised Model Development

### 4.1 Models Evaluated

The following algorithms were trained and compared:

**Logistic Regression**

Used as an interpretable classification baseline. It estimates refund probability and provides coefficients that help explain the relationship between input features and predicted risk.

**Random Forest**

Used to capture nonlinear relationships and interactions through an ensemble of decision trees.

**XGBoost**

Used as a gradient-boosting model to evaluate whether sequential tree learning improves predictive performance.

### 4.2 Cross-Validation Results

Five-fold stratified cross-validation was performed using ROC-AUC.

| Model | Mean CV ROC-AUC | Standard deviation |
|---|---:|---:|
| Logistic Regression | 0.7729 | 0.0231 |
| Random Forest | 0.7480 | 0.0200 |
| XGBoost | 0.7472 | 0.0130 |

Logistic Regression achieved the highest mean cross-validation ROC-AUC and was selected as the champion model.

### 4.3 Test-Set Performance

The following results were obtained on the held-out test set.

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Accuracy | 0.7438 | 0.9000 | 0.9125 |
| Precision | 0.2479 | 0.5676 | 0.8571 |
| Recall | 0.6941 | 0.2471 | 0.2118 |
| F1-score | 0.3653 | 0.3443 | 0.3396 |
| ROC-AUC | 0.7994 | 0.7330 | 0.7452 |

Accuracy alone is not sufficient for this problem because the dataset is imbalanced.

The Logistic Regression model achieved substantially higher recall than the tree-based models. It therefore identified a larger proportion of actual refund cases at the selected threshold.

The other models achieved higher accuracy and precision but missed more actual refund cases.

### 4.4 Baseline Comparison

A simple majority-class baseline that predicts no refund for every order achieved 89.38% accuracy.

However, its refund recall is zero.

This demonstrates why accuracy alone can give a misleading impression of model quality on an imbalanced dataset.

## 5. Hyperparameter Tuning

Random Forest was tuned using GridSearchCV, while XGBoost was tuned using RandomizedSearchCV.

### 5.1 Tuned Random Forest

Best parameters:

| Parameter | Selected value |
|---|---:|
| n_estimators | 300 |
| max_depth | 8 |
| min_samples_leaf | 5 |

Best cross-validation ROC-AUC: **0.7569**

### 5.2 Tuned XGBoost

Best parameters:

| Parameter | Selected value |
|---|---:|
| n_estimators | 100 |
| max_depth | 3 |
| learning_rate | 0.05 |
| subsample | 0.7 |
| colsample_bytree | 0.8 |
| min_child_weight | 5 |

Best cross-validation ROC-AUC: **0.7631**

### 5.3 Comparison After Tuning

| Model | Mean CV ROC-AUC |
|---|---:|
| Logistic Regression | 0.7729 |
| Tuned Random Forest | 0.7569 |
| Tuned XGBoost | 0.7631 |

Neither tuned tree-based model exceeded Logistic Regression.

Therefore, Logistic Regression was retained as the champion model.

## 6. Prediction Threshold and Business Cost

A probability threshold determines when an order is classified as high refund risk.

The default threshold of 0.5 was evaluated alongside 0.2, 0.3, and 0.4.

The assumed business costs were:

- False Positive: ₹15
- False Negative: ₹120

A false positive means an order is flagged as high risk even though it does not receive a refund.

A false negative means an actual refund case is missed by the model.

### 6.1 Threshold Evaluation

| Threshold | TP | FP | FN | TN | Precision | Recall | F1-score | Total cost (₹) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 83 | 606 | 2 | 109 | 0.1205 | 0.9765 | 0.2145 | 9,330 |
| 0.3 | 79 | 439 | 6 | 276 | 0.1525 | 0.9294 | 0.2620 | 7,305 |
| 0.4 | 69 | 295 | 16 | 420 | 0.1896 | 0.8118 | 0.3073 | 6,345 |
| 0.5 | 59 | 179 | 26 | 536 | 0.2479 | 0.6941 | 0.3653 | 5,805 |

### 6.2 Selected Threshold

The threshold of 0.5 produced the lowest total cost among the four tested thresholds.

It was therefore retained.

However, the threshold also produces 26 false negatives. Since missing a refund case may have a higher assumed cost, threshold selection should be reviewed whenever business priorities or cost assumptions change.

The selected threshold is an experimental decision based on the specified cost assumptions, not a universal optimum.

## 7. Feature Importance Analysis

Feature importance was examined using Random Forest importance and permutation importance.

### 7.1 Random Forest Feature Importance

| Feature | Importance |
|---|---:|
| actual_delivery_min | 0.3406 |
| restaurant_rating | 0.1006 |
| promised_eta_min | 0.0886 |
| delivery_distance_km | 0.0841 |
| order_hour | 0.0700 |
| customer_tenure_days | 0.0665 |
| order_value_inr | 0.0636 |
| avg_order_value_inr | 0.0610 |
| customer_age | 0.0506 |
| orders_last_90d | 0.0374 |
| items_count | 0.0314 |
| segment | 0.0054 |

Actual delivery time had the highest Random Forest importance.

### 7.2 Permutation Importance

Permutation importance measures the reduction in model performance when a feature's values are randomly shuffled.

| Feature | Mean importance |
|---|---:|
| actual_delivery_min | 0.2576 |
| promised_eta_min | 0.0729 |
| restaurant_rating | 0.0511 |
| order_value_inr | 0.0041 |
| orders_last_90d | 0.0035 |
| customer_tenure_days | 0.0026 |
| segment | 0.0019 |
| customer_age | 0.0002 |
| avg_order_value_inr | -0.0001 |
| items_count | -0.0007 |
| delivery_distance_km | -0.0008 |
| order_hour | -0.0008 |

Actual delivery time was also the strongest feature under permutation importance.

Small negative permutation values indicate that shuffling a feature did not reduce performance in this evaluation. They should not be interpreted as evidence of a protective causal effect.

## 8. Fairness Analysis Across City Tiers

The model was evaluated separately for Metro and Tier-2 customers to identify differences in prediction behaviour.

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Sample size | 634 | 166 |
| Actual positive cases | 67 | 18 |
| Predicted positive share | 26.50% | 42.17% |
| Precision | 0.2619 | 0.2143 |
| Recall | 0.6567 | 0.8333 |
| F1-score | 0.3745 | 0.3409 |

### 8.1 Interpretation

Tier-2 customers had higher observed recall but lower precision than Metro customers.

The model flagged a larger proportion of Tier-2 orders as high risk.

However, the Tier-2 test group contained only 18 actual positive cases. The resulting metrics may be unstable and should not be treated as definitive evidence of fairness or unfairness.

Further evaluation on larger and more representative datasets is required.

## 9. Model Versioning and Prediction Reproducibility

Two model versions were maintained:

| Version | Model | CV ROC-AUC | Purpose |
|---|---|---:|---|
| v1 | Initial Logistic Regression | 0.7729 | Initial model |
| v2 | Selected Logistic Regression | 0.7729 | Champion model |

The selected model package is stored at:

`models/model_v2.pkl`

Other model artifacts include:

- `models/model_logistic.pkl`
- `models/model_random_forest.pkl`
- `models/model_xgboost.pkl`

Prediction functions are implemented in `src/predict.py`.

Both individual and batch prediction workflows were verified.

The maximum absolute probability difference observed in the single-versus-batch comparison was approximately:

`1.11 × 10⁻¹⁶`

This is substantially below the required tolerance of `1 × 10⁻⁹`.

The verification passed.

## 10. Limitations and Future Improvements

1. The models use synthetic data and may not represent real customer behaviour.
2. The dataset contains class imbalance, which affects precision and recall.
3. The cost values used for threshold selection are assumptions and require business validation.
4. Fairness metrics for Tier-2 customers are based on a relatively small number of positive test cases.
5. Actual delivery time may not be available when an order is first placed. Therefore, the model's usefulness depends on when the prediction is generated.
6. Feature importance indicates predictive contribution, not causation.
7. Performance should be monitored for data drift, changes in refund patterns, and differences across customer groups.

Future improvements include evaluating the model on representative real-world data, recalibrating probability estimates, monitoring subgroup performance, and reviewing the threshold with operational stakeholders.

## 11. Conclusion

Customer segmentation identified three interpretable customer groups, with the frequent-customer segment showing the lowest observed refund rate.

Among the three supervised algorithms, Logistic Regression achieved the highest cross-validation ROC-AUC of approximately 0.7729 and was selected as the champion model.

Threshold analysis selected 0.5 as the lowest-cost option among the four evaluated thresholds under the assumed business costs.

Feature importance consistently identified actual delivery time as the strongest predictive feature.

The final model provides an experimental refund-risk estimate that can support customer-care prioritisation. It should not be used as the sole basis for automatically approving or rejecting customer refunds.
### 3.5 Saved Segmentation Artifacts

The segmentation pipeline saves the following artifacts:

- `models/segmenter.pkl`: Trained K-Means segmentation model.
- `data/processed/customer_segments.csv`: Customer-level segment assignments.
- `data/processed/segment_profiles.csv`: Aggregated customer segment profiles.

These artifacts allow the segmentation results to be reused without repeating the entire clustering process.
