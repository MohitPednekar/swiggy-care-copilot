# Performance Benchmark Report

## 1. Objective

Evaluate the execution speed of the Swiggy Care Copilot refund-risk prediction model for individual and batch predictions.

## 2. Experimental Setup

- Model: Logistic Regression (v2)
- Dataset: 4,000 cleaned orders
- Individual prediction iterations: 100
- Batch prediction size: 4,000 orders
- Benchmarking library: Python `time.perf_counter()`
- Execution environment: Local Windows laptop

## 3. Results

| Metric | Result |
|---|---:|
| Individual predictions tested | 100 |
| Average individual prediction time | 0.003949 seconds |
| Batch records processed | 4,000 |
| Total batch prediction time | 0.041361 seconds |
| Average batch time per order | 0.00001034 seconds |

## 4. Analysis

The model successfully processed 100 individual prediction requests and completed batch prediction for 4,000 orders in approximately 41.36 milliseconds.

Batch processing reduces repeated prediction overhead by processing multiple records together.

## 5. Limitations

- Results represent a local laptop environment.
- Measurements may vary with system load and hardware.
- These measurements exclude network latency and external API overhead.
- They are not production-scale load-test results.

## 6. Reproduction

Run:

```powershell
python -m src.benchmark
```

The generated batch predictions are saved to `data/processed/benchmark_predictions.csv`.
