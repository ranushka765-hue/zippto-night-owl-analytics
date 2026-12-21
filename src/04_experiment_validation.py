
import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path("data/raw")
PROCESSED = Path("data/processed")

orders = pd.read_csv(PROCESSED / "orders_clean.csv")
assignments = pd.read_csv(
    RAW / "experiment_assignment.csv",
    dtype={"customer_id": str}
)

print("===== ASSIGNMENT DATA =====")
print("Rows:", len(assignments))
print("Unique customers:", assignments["customer_id"].nunique())
print("\nGroup counts:")
print(assignments["experiment_group"].value_counts())

print("\nFirst 10 assignment records:")
print(assignments.head(10).to_string(index=False))

print("\nAssignment timestamp examples:")
print(assignments["assigned_at"].head(10).to_list())

print("\n===== ASSIGNMENT TIMESTAMP FORMAT =====")
print(
    "UTC-stamped assignment rows:",
    assignments["assigned_at"].astype(str).str.endswith("Z").sum()
)

# Parse assignment timestamps safely.
def to_ist(value):
    if pd.isna(value):
        return pd.NaT

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is not None:
        return timestamp.tz_convert("Asia/Kolkata")

    return timestamp.tz_localize("Asia/Kolkata")

assignments["assigned_at_ist"] = (
    assignments["assigned_at"].apply(to_ist)
)

orders["created_at_ist"] = pd.to_datetime(
    orders["created_at_ist"], utc=True
).dt.tz_convert("Asia/Kolkata")

launch = pd.Timestamp(
    "2026-09-28 00:00:00",
    tz="Asia/Kolkata"
)

launch_orders = orders[
    orders["created_at_ist"] >= launch
].copy()

experiment_orders = launch_orders.merge(
    assignments[
        ["customer_id", "experiment_group", "assigned_at_ist"]
    ],
    on="customer_id",
    how="inner",
    validate="many_to_one"
)

before_assignment = (
    experiment_orders["created_at_ist"]
    < experiment_orders["assigned_at_ist"]
)

print("\n===== ORDER ELIGIBILITY =====")
print("Launch orders:", len(launch_orders))
print("Orders matched to assigned customers:", len(experiment_orders))
print("Orders before customer assignment:", int(before_assignment.sum()))
print("Orders on/after assignment:", int((~before_assignment).sum()))

print("\n===== ASSIGNMENT DATE RANGE =====")
print("First assignment:", assignments["assigned_at_ist"].min())
print("Last assignment:", assignments["assigned_at_ist"].max())

print("\n===== ASSIGNED USER GROUPS =====")
print(
    assignments.groupby("experiment_group")["customer_id"]
    .nunique()
)

print("\nEXPERIMENT VALIDATION COMPLETE")
