
import pandas as pd

df = pd.read_csv("data/processed/orders_clean.csv")

# 1. Five-number summaries
numeric_columns = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating"
]

print("\n========== FIVE NUMBER SUMMARY ==========")
print(df[numeric_columns].describe().loc[
    ["min", "25%", "50%", "75%", "max"]
])

# 2. Skewness
print("\n========== SKEWNESS ==========")
skewness = df[numeric_columns].skew().sort_values(
    key=abs, ascending=False
)
print(skewness)

# 3. IQR outlier counts
print("\n========== IQR OUTLIERS ==========")

for col in numeric_columns:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = ((df[col] < lower) | (df[col] > upper)).sum()

    print(f"{col}: {count} outliers")

# 4. Numeric correlations with refund_requested
print("\n========== REFUND CORRELATIONS ==========")

correlations = (
    df.select_dtypes(include="number")
    .corr()["refund_requested"]
    .drop("refund_requested")
)

correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

print(correlations)

# 5. Refund rates by categories
print("\n========== REFUND RATE BY CITY TIER ==========")
print(df.groupby("city_tier", observed=True)["refund_requested"].mean())

print("\n========== REFUND RATE BY PAYMENT MODE ==========")
print(df.groupby("payment_mode", observed=True)["refund_requested"].mean())

print("\n========== REFUND RATE BY WEATHER ==========")
print(df.groupby("weather", observed=True)["refund_requested"].mean())

# 6. Save report
report = []

report.append("# Exploratory Data Analysis Findings\n")

report.append("## Five-number summaries\n")
report.append(
    df[numeric_columns].describe()
    .loc[["min", "25%", "50%", "75%", "max"]]
    .to_markdown()
)

report.append("\n## Skewness\n")
report.append(skewness.to_frame("Skewness").to_markdown())

report.append("\n## IQR outlier counts\n")

for col in numeric_columns:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    count = (
        (df[col] < q1 - 1.5 * iqr) |
        (df[col] > q3 + 1.5 * iqr)
    ).sum()

    report.append(f"- {col}: {count}")

report.append("\n## Correlation with refund_requested\n")
report.append(correlations.to_frame("Correlation").to_markdown())

for col in ["city_tier", "payment_mode", "weather"]:
    rates = df.groupby(col, observed=True)["refund_requested"].mean()
    report.append(f"\n## Refund rate by {col}\n")
    report.append(rates.to_frame("Refund rate").to_markdown())

with open("docs/eda_findings.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print("\nEDA report saved to docs/eda_findings.md")
