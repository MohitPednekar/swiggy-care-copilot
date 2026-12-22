
import pandas as pd


def clean_orders(df):
    """Remove exact duplicates, handle missing values and flag high-value orders."""

    df = df.copy()

    # Remove exact duplicate rows
    df = df.drop_duplicates(keep="first").copy()

    # Convert dates using the generator's DD-MM-YYYY format
    df["order_date"] = pd.to_datetime(
        df["order_date"],
        format="%d-%m-%Y",
        errors="raise"
    )

    # Fill missing numerical values using median
    df["restaurant_rating"] = df["restaurant_rating"].fillna(
        df["restaurant_rating"].median()
    )

    df["customer_age"] = df["customer_age"].fillna(
        df["customer_age"].median()
    )

    # Detect high-value orders using IQR
    q1 = df["order_value_inr"].quantile(0.25)
    q3 = df["order_value_inr"].quantile(0.75)
    iqr = q3 - q1

    upper_fence = q3 + 1.5 * iqr

    df["is_high_value_order"] = (
        df["order_value_inr"] > upper_fence
    )

    # Validate cleaned data
    assert df["order_id"].is_unique
    assert df.isnull().sum().sum() == 0

    return df


def build_features(df):
    """Create engineered and encoded features for modelling."""

    df = df.copy()

    # Date features
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.dayofweek
    df["is_weekend"] = df["order_dayofweek"].isin([5, 6]).astype(int)

    # Delivery features
    df["delay_min"] = (
        df["actual_delivery_min"] - df["promised_eta_min"]
    )

    df["delay_ratio"] = (
        df["delay_min"] / df["promised_eta_min"].replace(0, 1)
    )

    # Order value per item
    df["value_per_item"] = (
        df["order_value_inr"] / df["items_count"].replace(0, 1)
    )

    # Distance bands
    df["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=[-float("inf"), 2, 5, 8, float("inf")],
        labels=["Short", "Medium", "Long", "Very Long"]
    )

    # Ordinal membership encoding
    membership_order = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    df["membership_level_encoded"] = (
        df["membership_level"].map(membership_order)
    )

    if df["membership_level_encoded"].isnull().any():
        raise ValueError("Unexpected membership level found.")

    # One-hot encode nominal categorical columns
    categorical_columns = [
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather"
    ]

    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        dtype=int
    )

    return df


if __name__ == "__main__":

    raw_orders = pd.read_csv("data/raw/orders.csv")

    # Clean data
    clean_df = clean_orders(raw_orders)

    clean_df.to_csv(
        "data/processed/orders_clean.csv",
        index=False
    )

    # Build features
    features_df = build_features(clean_df)

    features_df.to_csv(
        "data/processed/orders_features.csv",
        index=False
    )

    print("Cleaning completed!")
    print("Cleaned shape:", clean_df.shape)
    print("Remaining missing values:", clean_df.isnull().sum().sum())
    print("Duplicate rows:", clean_df.duplicated().sum())
    print("Unique order IDs:", clean_df["order_id"].nunique())
    print("High-value orders:", clean_df["is_high_value_order"].sum())

    print("\nFeature engineering completed!")
    print("Feature dataset shape:", features_df.shape)
    print("\nGenerated files:")
    print("data/processed/orders_clean.csv")
    print("data/processed/orders_features.csv")
