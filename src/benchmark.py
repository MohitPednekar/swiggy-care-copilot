
import time
import pandas as pd

from src.predict import predict_one, predict_batch, load_model


INPUT_FILE = "data/processed/orders_model.csv"
OUTPUT_FILE = "data/processed/benchmark_predictions.csv"

# Load dataset and model feature names
df = pd.read_csv(INPUT_FILE)
features = load_model("v2")["features"]

# Prepare one real order
sample_order = df.iloc[0][features].to_dict()

# Benchmark 100 individual predictions
individual_times = []

for _ in range(100):
    start = time.perf_counter()

    predict_one(sample_order, version="v2")

    individual_times.append(time.perf_counter() - start)

average_time = sum(individual_times) / len(individual_times)

# Benchmark batch prediction
start = time.perf_counter()

predict_batch(
    INPUT_FILE,
    OUTPUT_FILE,
    version="v2"
)

batch_time = time.perf_counter() - start

print("\n========== PERFORMANCE BENCHMARK ==========")
print(f"Individual predictions tested: 100")
print(f"Average individual prediction: {average_time:.6f} seconds")
print(f"Batch records processed: {len(df)}")
print(f"Total batch prediction time: {batch_time:.6f} seconds")
print(f"Average batch time per order: {batch_time / len(df):.6f} seconds")
print(f"Batch output: {OUTPUT_FILE}")
print("============================================")
