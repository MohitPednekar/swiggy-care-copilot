
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    GridSearchCV, RandomizedSearchCV, cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("data/processed/orders_model.csv")

TARGET = "refund_requested"
X = df.drop(columns=[TARGET, "order_id", "customer_id", "order_date"], errors="ignore")
X = X.select_dtypes(include=[np.number])
y = df[TARGET].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Logistic Regression CV benchmark
logistic = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=42
    ))
])

logistic_scores = cross_val_score(
    logistic, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
)

print("Logistic Regression CV ROC-AUC:", logistic_scores.mean())

# Random Forest Grid Search
rf = RandomForestClassifier(
    class_weight="balanced", random_state=42, n_jobs=-1
)

rf_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [8, 12, None],
    "min_samples_leaf": [1, 3, 5]
}

rf_search = GridSearchCV(
    rf, rf_grid, scoring="roc_auc",
    cv=cv, n_jobs=-1, verbose=1
)

print("\nTuning Random Forest...")
rf_search.fit(X_train, y_train)

print("RF best parameters:", rf_search.best_params_)
print("RF best CV ROC-AUC:", rf_search.best_score_)

# XGBoost Randomized Search
xgb = XGBClassifier(
    eval_metric="logloss",
    random_state=42,
    n_jobs=1
)

xgb_params = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 4, 5],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
    "min_child_weight": [1, 3, 5]
}

xgb_search = RandomizedSearchCV(
    xgb, xgb_params,
    n_iter=10,
    scoring="roc_auc",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nTuning XGBoost...")
xgb_search.fit(X_train, y_train)

print("XGB best parameters:", xgb_search.best_params_)
print("XGB best CV ROC-AUC:", xgb_search.best_score_)

# Choose champion by CV ROC-AUC
candidates = {
    "Logistic Regression": logistic_scores.mean(),
    "Tuned Random Forest": rf_search.best_score_,
    "Tuned XGBoost": xgb_search.best_score_
}

champion_name = max(candidates, key=candidates.get)

if champion_name == "Logistic Regression":
    champion = logistic
elif champion_name == "Tuned Random Forest":
    champion = rf_search.best_estimator_
else:
    champion = xgb_search.best_estimator_

print("\nChampion:", champion_name)
print("Champion CV ROC-AUC:", candidates[champion_name])

# Fit selected champion on training data
champion.fit(X_train, y_train)
probabilities = champion.predict_proba(X_test)[:, 1]

# Evaluate thresholds by business cost
threshold_results = []

for threshold in [0.2, 0.3, 0.4, 0.5]:
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    total_cost = fp * 15 + fn * 120

    threshold_results.append({
        "threshold": threshold,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "cost_INR": total_cost
    })

threshold_df = pd.DataFrame(threshold_results)

print("\n========== THRESHOLD COST ANALYSIS ==========")
print(threshold_df.to_string(index=False))

best_threshold = threshold_df.loc[
    threshold_df["cost_INR"].idxmin(), "threshold"
]

print("\nLowest cost threshold:", best_threshold)

# Save tuned champion
joblib.dump({
    "model": champion,
    "model_name": champion_name,
    "features": list(X.columns),
    "threshold": float(best_threshold)
}, "models/model_v2.pkl")

threshold_df.to_csv("docs/threshold_analysis.csv", index=False)

pd.DataFrame([
    {"model": name, "cv_roc_auc": score}
    for name, score in candidates.items()
]).to_csv("docs/tuned_model_comparison.csv", index=False)

print("\nTuning and threshold analysis saved.")
