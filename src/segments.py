
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def build_customer_table(df):
    """Create one row per customer."""

    customer_table = (
        df.groupby("customer_id")
        .agg(
            orders_last_90d=("orders_last_90d", "first"),
            avg_order_value_inr=("avg_order_value_inr", "first"),
            customer_tenure_days=("customer_tenure_days", "first")
        )
        .reset_index()
    )

    return customer_table


def segment_customers(df):
    """Cluster customers using KMeans and profile each segment."""

    customer_table = build_customer_table(df)

    features = [
        "orders_last_90d",
        "avg_order_value_inr",
        "customer_tenure_days"
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customer_table[features])

    results = []

    for k in range(2, 7):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(X_scaled, labels)
        })

    results_df = pd.DataFrame(results)

    print("\n========== KMEANS EVALUATION ==========")
    print(results_df.to_string(index=False))

    # Select K using the highest silhouette score
    best_k = int(
        results_df.loc[
            results_df["silhouette"].idxmax(), "k"
        ]
    )

    print("\nSelected K:", best_k)

    final_model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10
    )

    customer_table["segment"] = final_model.fit_predict(X_scaled)

    # Segment profiles
    profiles = (
        customer_table.groupby("segment")
        .agg(
            customer_count=("customer_id", "count"),
            avg_orders=("orders_last_90d", "mean"),
            avg_order_value=("avg_order_value_inr", "mean"),
            avg_tenure=("customer_tenure_days", "mean")
        )
        .reset_index()
    )

    # Order-level refund rate by customer segment
    orders_with_segments = df.merge(
        customer_table[["customer_id", "segment"]],
        on="customer_id",
        how="left"
    )

    refund_rates = (
        orders_with_segments.groupby("segment")["refund_requested"]
        .mean()
        .reset_index(name="refund_rate")
    )

    profiles = profiles.merge(
        refund_rates,
        on="segment"
    )

    print("\n========== CUSTOMER SEGMENT PROFILES ==========")
    print(profiles.to_string(index=False))

    # Save outputs
    customer_table.to_csv(
        "data/processed/customer_segments.csv",
        index=False
    )

    orders_with_segments.to_csv(
        "data/processed/orders_model.csv",
        index=False
    )

    joblib.dump(
        {
            "scaler": scaler,
            "model": final_model,
            "features": features,
            "best_k": best_k
        },
        "models/segmenter.pkl"
    )

    results_df.to_csv(
        "data/processed/kmeans_evaluation.csv",
        index=False
    )

    profiles.to_csv(
        "data/processed/segment_profiles.csv",
        index=False
    )

    print("\nSegmentation files saved successfully.")

    return customer_table, orders_with_segments, profiles


if __name__ == "__main__":

    orders = pd.read_csv(
        "data/processed/orders_clean.csv"
    )

    segment_customers(orders)
