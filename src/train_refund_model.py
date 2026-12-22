
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
from xgboost import XGBClassifier

# 1. Load the feature dataset
df = pd.read_csv("data/processed/orders_model.csv")

TARGET = "refund_requested"

# 2. Separate target and remove identifiers
drop_columns = [
    TARGET, "order_id", "customer_id", "order_date"
]

X = df.drop(columns=drop_columns, errors="ignore")
X = X.select_dtypes(include=[np.number]).copy()
y = df[TARGET].astype(int)

print("Dataset shape:", df.shape)
print("Feature count:", X.shape[1])
print("\nTarget distribution:")
print(y.value_counts())

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

# 4. Majority-class baseline
baseline_prediction = np.zeros(len(y_test), dtype=int)

print("\n========== BASELINE ==========")
print("Accuracy:", accuracy_score(y_test, baseline_prediction))
print("Recall:", recall_score(y_test, baseline_prediction, zero_division=0))

# 5. Define models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        oob_score=True,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# 6. Evaluate models
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    print(f"\n========== {name} ==========")

    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=cv, scoring="roc_auc", n_jobs=-1
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("CV ROC-AUC mean:", round(cv_scores.mean(), 4))
    print("CV ROC-AUC std:", round(cv_scores.std(), 4))
    print("Test accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Test precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
    print("Test recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
    print("Test F1:", round(f1_score(y_test, predictions, zero_division=0), 4))
    print("Test ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))

    results[name] = {
        "model": model,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std()
    }

    if name == "Random Forest":
        print("OOB score:", round(model.oob_score_, 4))

# 7. Select champion using cross-validation only
champion_name = max(results, key=lambda name: results[name]["cv_mean"])
champion = results[champion_name]["model"]

print("\n========== CHAMPION MODEL ==========")
print("Selected:", champion_name)
print("CV ROC-AUC:", round(results[champion_name]["cv_mean"], 4))

# 8. Save models and feature information
joblib.dump(models["Logistic Regression"], "models/model_logistic.pkl")
joblib.dump(models["Random Forest"], "models/model_random_forest.pkl")
joblib.dump(models["XGBoost"], "models/model_xgboost.pkl")

joblib.dump({
    "model": champion,
    "model_name": champion_name,
    "features": list(X.columns),
    "threshold": 0.5
}, "models/model_v2.pkl")

pd.DataFrame([
    {
        "model": name,
        "cv_roc_auc_mean": values["cv_mean"],
        "cv_roc_auc_std": values["cv_std"]
    }
    for name, values in results.items()
]).to_csv("docs/model_comparison.csv", index=False)

print("\nModels and comparison results saved successfully.")
