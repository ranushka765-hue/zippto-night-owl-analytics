
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

orders_path = ROOT / "data" / "processed" / "orders_clean.csv"
assignment_path = ROOT / "data" / "raw" / "experiment_assignment.csv"
rider_cost_path = ROOT / "data" / "raw" / "cost_rider_by_hour.csv"
cost_sheet_path = ROOT / "data" / "raw" / "cost_sheet.json"

output_dir = ROOT / "data" / "public"
output_dir.mkdir(parents=True, exist_ok=True)

print("Loading cleaned orders...")
orders = pd.read_csv(orders_path)

print("Loading experiment assignments...")
assignments = pd.read_csv(assignment_path)

print("Loading rider costs...")
rider_costs = pd.read_csv(rider_cost_path)

with open(cost_sheet_path, "r", encoding="utf-8") as f:
    costs = json.load(f)

# Keep delivered orders only
orders = orders[orders["status"] == "DELIVERED"].copy()

# Convert timestamps and extract the calendar date
orders["created_at_ist"] = pd.to_datetime(
    orders["created_at_ist"],
    errors="coerce",
    utc=True
).dt.tz_convert("Asia/Kolkata")

orders["order_date"] = (
    orders["created_at_ist"].dt.strftime("%Y-%m-%d")
)

# Attach experiment group using customer assignment
orders = orders.merge(
    assignments[["customer_id", "experiment_group"]],
    on="customer_id",
    how="left"
)

orders["experiment_group"] = (
    orders["experiment_group"].fillna("pre_launch")
)

# Attach rider cost by order hour
orders = orders.merge(
    rider_costs[["hour", "rider_cost_per_order"]],
    left_on="hour_ist",
    right_on="hour",
    how="left"
)

if orders["rider_cost_per_order"].isna().any():
    raise ValueError("Some orders do not have a matching rider cost.")

# Calculate variable contribution.
# Night-store fixed costs are deliberately kept separate.
orders["variable_contribution"] = (
    costs["gross_margin_on_goods"]
    * (orders["gmv"] - orders["discount"])
    + orders["delivery_fee"]
    - orders["rider_cost_per_order"]
    - costs["packaging_cost_per_order"]
)

orders["on_time_orders"] = (
    orders["delivered_minutes"] <= orders["promised_minutes"]
).astype(int)

# Aggregate: no customer IDs, order IDs, rider IDs or store IDs
group_columns = [
    "order_date",
    "city_clean",
    "hour_ist",
    "day_type",
    "since_launch",
    "experiment_group"
]

public_data = (
    orders.groupby(group_columns, dropna=False)
    .agg(
        orders=("gmv", "size"),
        gmv=("gmv", "sum"),
        discount=("discount", "sum"),
        delivery_fee=("delivery_fee", "sum"),
        variable_contribution=("variable_contribution", "sum"),
        on_time_orders=("on_time_orders", "sum"),
        delivered_minutes_total=("delivered_minutes", "sum"),
        promised_minutes_total=("promised_minutes", "sum")
    )
    .reset_index()
)

public_data["on_time_rate"] = (
    public_data["on_time_orders"] / public_data["orders"]
)

output_path = output_dir / "dashboard_aggregates.csv"
public_data.to_csv(output_path, index=False)

print("\nPUBLIC DATASET CREATED")
print("Output:", output_path)
print("Aggregated rows:", len(public_data))
print("Columns:", public_data.columns.tolist())
print("Total delivered orders:", public_data["orders"].sum())

# Check that no individual identifiers were included
forbidden_columns = {
    "order_id",
    "customer_id",
    "rider_id",
    "store_id",
    "promo_code"
}

assert forbidden_columns.isdisjoint(public_data.columns)

print("\nPrivacy column check: PASSED")
