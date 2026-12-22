
import pandas as pd
import numpy as np
import joblib

MODEL_PATHS = {
    "v1": "models/model_logistic.pkl",
    "v2": "models/model_v2.pkl"
}

def load_model(version="v2"):
    if version not in MODEL_PATHS:
        raise ValueError("Unsupported model version. Use v1 or v2.")

    package = joblib.load(MODEL_PATHS[version])

    # v1 is the original Logistic Regression pipeline.
    if version == "v1":
        return {
            "model": package,
            "model_name": "Initial Logistic Regression",
            "features": list(package.feature_names_in_),
            "threshold": 0.5
        }

    return package


def prepare_features(order_dict, feature_names):
    row = pd.DataFrame([order_dict])

    # Keep only features used during training, in the same order.
    row = row.reindex(columns=feature_names)

    # Convert inputs to numeric and reject missing values.
    row = row.apply(pd.to_numeric, errors="coerce")

    if row.isnull().any().any():
        missing = row.columns[row.isnull().any()].tolist()
        raise ValueError(f"Missing or invalid model features: {missing}")

    return row


def predict_one(order_dict, version="v2"):
    package = load_model(version)

    model = package["model"]
    feature_names = package["features"]
    threshold = package["threshold"]

    features = prepare_features(order_dict, feature_names)

    probability = float(model.predict_proba(features)[0, 1])
    prediction = int(probability >= threshold)

    return {
        "model_version": version,
        "model_name": package["model_name"],
        "refund_probability": probability,
        "risk_threshold": threshold,
        "refund_risk_prediction": prediction
    }


def predict_batch(input_csv, output_csv, version="v2"):
    package = load_model(version)

    df = pd.read_csv(input_csv)
    feature_names = package["features"]

    features = df.reindex(columns=feature_names)
    features = features.apply(pd.to_numeric, errors="coerce")

    if features.isnull().any().any():
        raise ValueError("Input CSV contains missing or invalid model features.")

    probabilities = package["model"].predict_proba(features)[:, 1]

    df["refund_probability"] = probabilities
    df["risk_threshold"] = package["threshold"]
    df["refund_risk_prediction"] = (
        probabilities >= package["threshold"]
    ).astype(int)

    df.to_csv(output_csv, index=False)

    return df


if __name__ == "__main__":
    df = pd.read_csv("data/processed/orders_model.csv")

    # Select a real sample order from the dataset.
    sample = df.iloc[0].to_dict()

    print("========== SINGLE ORDER ==========")
    print(predict_one(sample))

    # Batch prediction using the existing dataset.
    results = predict_batch(
        "data/processed/orders_model.csv",
        "data/processed/batch_predictions.csv"
    )

    print("\n========== BATCH RESULTS ==========")
    print("Rows predicted:", len(results))
    print("Output saved to data/processed/batch_predictions.csv")
    print(results[[
        "refund_probability",
        "risk_threshold",
        "refund_risk_prediction"
    ]].head())
