
import pandas as pd


def read_orders(path="data/raw/orders.csv"):
    """Read the raw orders dataset."""
    return pd.read_csv(path)


def read_tickets(path="data/raw/tickets.csv"):
    """Read the raw support tickets dataset."""
    return pd.read_csv(path)


def audit_orders(df):
    """Audit the orders dataset and return key data-quality information."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing_values": df.isnull().sum(),
        "duplicate_rows": df.duplicated().sum(),
        "numeric_summary": df.describe().T
    }


if __name__ == "__main__":
    orders = read_orders()
    tickets = read_tickets()

    audit = audit_orders(orders)

    print("\n========== ORDERS DATASET ==========")
    print("Shape:", audit["shape"])

    print("\nColumn data types:")
    print(audit["dtypes"])

    print("\nMissing values:")
    print(audit["missing_values"])

    print("\nDuplicate rows:")
    print(audit["duplicate_rows"])

    print("\nNumeric summary:")
    print(audit["numeric_summary"])

    print("\n========== TICKETS DATASET ==========")
    print("Shape:", tickets.shape)
    print("\nTicket categories:")
    print(tickets.iloc[:, -1].value_counts())
