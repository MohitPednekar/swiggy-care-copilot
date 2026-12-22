
import pandas as pd
import numpy as np

from predict import predict_one, predict_batch

# Load 20 real orders
df = pd.read_csv("data/processed/orders_model.csv").head(20)

# Single-order predictions
single_probabilities = []

for _, row in df.iterrows():
    result = predict_one(row.to_dict(), version="v2")
    single_probabilities.append(result["refund_probability"])

# Batch predictions
df.to_csv("data/processed/verification_input.csv", index=False)

batch_results = predict_batch(
    "data/processed/verification_input.csv",
    "data/processed/verification_output.csv",
    version="v2"
)

batch_probabilities = batch_results["refund_probability"].to_numpy()

# Compare
differences = np.abs(
    np.array(single_probabilities) - batch_probabilities
)

print("Orders tested:", len(df))
print("Maximum absolute difference:", differences.max())
print("All within 1e-9:", np.all(differences < 1e-9))

assert np.all(differences < 1e-9), "Predictions do not match!"

print("Verification passed successfully.")
