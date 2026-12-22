
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)

# Load data
df = pd.read_csv("data/processed/orders_model.csv")

TARGET = "refund_requested"
X = df.drop(columns=[TARGET, "order_id", "customer_id", "order_date"], errors="ignore")
X = X.select_dtypes(include=[np.number])
y = df[TARGET].astype(int)
groups = df["city_tier"]

# Split consistently with previous scripts
X_train, X_test, y_train, y_test, group_train, group_test = train_test_split(
    X, y, groups,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Champion Logistic Regression
champion = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

champion.fit(X_train, y_train)
probabilities = champion.predict_proba(X_test)[:, 1]
threshold = 0.5
predictions = (probabilities >= threshold).astype(int)

# Save final champion package
joblib.dump({
    "model": champion,
    "model_name": "Logistic Regression",
    "features": list(X.columns),
    "threshold": threshold
}, "models/model_v2.pkl")

# 1. Logistic Regression coefficients
coefficients = champion.named_steps["model"].coef_[0]

coef_df = pd.DataFrame({
    "feature": X.columns,
    "coefficient": coefficients,
    "absolute_coefficient": np.abs(coefficients)
}).sort_values("absolute_coefficient", ascending=False)

print("\n========== LOGISTIC COEFFICIENTS ==========")
print(coef_df.to_string(index=False))

print("L1 zero coefficients: Not applicable (default L2 penalty)")
print("L2 zero coefficients:", int(np.sum(coefficients == 0)))
print("Solver:", champion.named_steps["model"].solver)

coef_df.to_csv("docs/logistic_coefficients.csv", index=False)

# 2. Random Forest impurity importance
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=8,
    min_samples_leaf=5,
    class_weight="balanced",
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_importance = pd.DataFrame({
    "feature": X.columns,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

print("\n========== RANDOM FOREST TOP 10 ==========")
print(rf_importance.head(10).to_string(index=False))
print("RF OOB score:", round(rf.oob_score_, 4))

rf_importance.to_csv("docs/rf_feature_importance.csv", index=False)

# 3. Permutation importance for champion
perm = permutation_importance(
    champion,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

perm_df = pd.DataFrame({
    "feature": X.columns,
    "importance_mean": perm.importances_mean,
    "importance_std": perm.importances_std
}).sort_values("importance_mean", ascending=False)

print("\n========== PERMUTATION IMPORTANCE TOP 10 ==========")
print(perm_df.head(10).to_string(index=False))

perm_df.to_csv("docs/permutation_importance.csv", index=False)

# 4. Fairness / group performance
print("\n========== CITY TIER FAIRNESS ANALYSIS ==========")

fairness_results = []

for group_name in ["Metro", "Tier-2"]:
    mask = group_test == group_name

    group_y = y_test[mask]
    group_pred = predictions[mask]

    tp = int(((group_y == 1) & (group_pred == 1)).sum())
    fp = int(((group_y == 0) & (group_pred == 1)).sum())
    fn = int(((group_y == 1) & (group_pred == 0)).sum())
    tn = int(((group_y == 0) & (group_pred == 0)).sum())

    result = {
        "city_tier": group_name,
        "sample_size": len(group_y),
        "actual_positive_count": int(group_y.sum()),
        "predicted_positive_share": float(group_pred.mean()),
        "precision": precision_score(group_y, group_pred, zero_division=0),
        "recall": recall_score(group_y, group_pred, zero_division=0),
        "f1": f1_score(group_y, group_pred, zero_division=0),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }

    fairness_results.append(result)

fairness_df = pd.DataFrame(fairness_results)
print(fairness_df.to_string(index=False))

fairness_df.to_csv("docs/fairness_city_tier.csv", index=False)

print("\nChampion test ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
print("Champion test confusion matrix:\n", confusion_matrix(y_test, predictions))
print("\nAnalysis files saved successfully.")
