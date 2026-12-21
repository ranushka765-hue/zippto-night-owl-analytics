
import pandas as pd
import json
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

print("=" * 65)
print("          ZIPPTO NIGHT OWL - DATA EXPLORATION")
print("=" * 65)

# Load datasets
files = [
    "orders.csv",
    "customers.csv",
    "stores.csv",
    "riders.csv",
    "experiment_assignment.csv"
]

datasets = {}

for file in files:
    path = DATA_DIR / file
    df = pd.read_csv(path)
    datasets[file] = df

    print(f"\n{'=' * 55}")
    print(f"FILE: {file}")
    print(f"{'=' * 55}")

    print("Rows and columns:", df.shape)
    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

# Detailed order analysis
orders = datasets["orders.csv"]

print("\n" + "=" * 65)
print("              ORDER DATA QUALITY CHECK")
print("=" * 65)

print("\n1. Total raw rows:", len(orders))

print("\n2. Exact duplicate rows:", orders.duplicated().sum())

print("\n3. Duplicate order IDs:",
      orders.duplicated(subset=["order_id"]).sum())

print("\n4. Order status distribution:")
print(orders["status"].value_counts(dropna=False))

print("\n5. Test orders:")
print(orders["is_test"].value_counts(dropna=False))

print("\n6. Source system distribution:")
print(orders["source_system"].value_counts(dropna=False))

print("\n7. Negative GMV rows:")
print((orders["gmv"] < 0).sum())

print("\n8. City spellings:")
print(orders["city"].value_counts(dropna=False))

# Timestamp inspection
timestamps = orders["created_at"].astype(str)

utc_rows = timestamps.str.endswith("Z")

print("\n9. UTC timestamp rows:", utc_rows.sum())
print("10. IST/local timestamp rows:", (~utc_rows).sum())

print("\n11. Timestamp examples:")
print(orders["created_at"].head(10).to_string(index=False))

# Cost information
with open(DATA_DIR / "cost_sheet.json", "r") as f:
    costs = json.load(f)

print("\n12. Cost sheet:")
print(json.dumps(costs, indent=4))

print("\n13. Rider cost by hour:")
print(pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv"))

print("\n" + "=" * 65)
print("             EXPLORATION COMPLETED")
print("=" * 65)
