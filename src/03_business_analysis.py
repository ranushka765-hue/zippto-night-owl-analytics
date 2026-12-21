
import json
from pathlib import Path

import numpy as np
import pandas as pd

# =========================================================
# 1. PATHS AND SETTINGS
# =========================================================

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
REPORTS = Path("reports")

REPORTS.mkdir(parents=True, exist_ok=True)

LAUNCH = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")
GROSS_MARGIN = 0.22
PACKAGING_COST = 7.0
NIGHT_STORE_COST = 2300.0

# =========================================================
# 2. LOAD CLEANED DATA
# =========================================================

orders = pd.read_csv(PROCESSED / "orders_clean.csv")
refunds = pd.read_csv(PROCESSED / "refunds_clean.csv")

stores = pd.read_csv(RAW / "stores.csv")
rider_costs = pd.read_csv(RAW / "cost_rider_by_hour.csv")
assignments = pd.read_csv(RAW / "experiment_assignment.csv")

# Parse timestamps saved in the cleaning step.
orders["created_at_ist"] = pd.to_datetime(
    orders["created_at_ist"], utc=True
).dt.tz_convert("Asia/Kolkata")

refunds["created_at_ist"] = pd.to_datetime(
    refunds["created_at_ist"], utc=True
).dt.tz_convert("Asia/Kolkata")

orders["hour_ist"] = orders["created_at_ist"].dt.hour
orders["order_date"] = orders["created_at_ist"].dt.date

orders["day_type"] = np.where(
    orders["hour_ist"].between(0, 3),
    "Night",
    "Day"
)

orders["since_launch"] = orders["created_at_ist"] >= LAUNCH

refunds["hour_ist"] = refunds["created_at_ist"].dt.hour
refunds["day_type"] = np.where(
    refunds["hour_ist"].between(0, 3),
    "Night",
    "Day"
)
refunds["since_launch"] = refunds["created_at_ist"] >= LAUNCH

# =========================================================
# 3. FILTER SINCE-LAUNCH ORDERS
# =========================================================

launch_orders = orders[orders["since_launch"]].copy()
launch_refunds = refunds[refunds["since_launch"]].copy()

print("=" * 65)
print("ZIP PTO BUSINESS ANALYSIS")
print("=" * 65)

print("All cleaned delivered orders:", len(orders))
print("Delivered orders since launch:", len(launch_orders))
print("Refund rows since launch:", len(launch_refunds))

# =========================================================
# 4. RIDER COST AND VARIABLE CONTRIBUTION
# =========================================================

rider_costs["hour"] = rider_costs["hour"].astype(int)

orders = orders.merge(
    rider_costs,
    left_on="hour_ist",
    right_on="hour",
    how="left",
    validate="many_to_one"
)

if orders["rider_cost_per_order"].isna().any():
    raise ValueError("Some order hours have no rider cost.")

orders["net_revenue"] = (
    GROSS_MARGIN * (orders["gmv"] - orders["discount"])
    + orders["delivery_fee"]
)

orders["variable_contribution"] = (
    orders["net_revenue"]
    - orders["rider_cost_per_order"]
    - PACKAGING_COST
)

launch_orders = orders[orders["since_launch"]].copy()

# =========================================================
# 5. NIGHT STORE COST INCLUDING ZERO-ORDER NIGHTS
# =========================================================

stores["night_enabled"] = (
    stores["night_enabled"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "yes"])
)

night_stores = stores[stores["night_enabled"]].copy()

first_night = LAUNCH.date()
last_night = launch_orders["created_at_ist"].max().date()

all_nights = pd.date_range(
    start=first_night,
    end=last_night,
    freq="D"
).date

# Create every enabled store x every night.
store_nights = pd.MultiIndex.from_product(
    [night_stores["store_id"], all_nights],
    names=["store_id", "order_date"]
).to_frame(index=False)

store_nights["fixed_cost"] = NIGHT_STORE_COST

# Actual night orders by store and date.
night_orders = launch_orders[
    launch_orders["day_type"] == "Night"
].copy()

orders_per_store_night = (
    night_orders.groupby(["store_id", "order_date"])
    .size()
    .reset_index(name="night_order_count")
)

store_nights = store_nights.merge(
    orders_per_store_night,
    on=["store_id", "order_date"],
    how="left"
)

store_nights["night_order_count"] = (
    store_nights["night_order_count"].fillna(0).astype(int)
)

# Include all fixed costs, even when order count is zero.
total_night_store_cost = store_nights["fixed_cost"].sum()

store_cost_by_city = store_nights.merge(
    night_stores[["store_id", "city"]],
    on="store_id",
    how="left"
).groupby("city")["fixed_cost"].sum()

print("\nNight-enabled stores:", len(night_stores))
print("Calendar nights charged:", len(all_nights))
print("Store-night combinations:", len(store_nights))
print("Total night store cost: Rs.", round(total_night_store_cost, 2))

# =========================================================
# 6. CONTRIBUTION MARGIN BY NIGHT AND DAY
# =========================================================

night_count = len(night_orders)
day_orders = launch_orders[launch_orders["day_type"] == "Day"].copy()
day_count = len(day_orders)

night_variable_total = night_orders["variable_contribution"].sum()
day_variable_total = day_orders["variable_contribution"].sum()

night_total_contribution = (
    night_variable_total - total_night_store_cost
)

day_total_contribution = day_variable_total

night_cm_per_order = (
    night_total_contribution / night_count
    if night_count else np.nan
)

day_cm_per_order = (
    day_total_contribution / day_count
    if day_count else np.nan
)

# City-level night contribution margin.
city_night = (
    night_orders.groupby("city_clean")
    .agg(
        orders=("order_id", "count"),
        variable_contribution=("variable_contribution", "sum")
    )
)

city_night["store_cost"] = store_cost_by_city
city_night["store_cost"] = city_night["store_cost"].fillna(0)

city_night["total_contribution"] = (
    city_night["variable_contribution"] - city_night["store_cost"]
)

city_night["cm_per_order"] = (
    city_night["total_contribution"] / city_night["orders"]
)

# =========================================================
# 7. QUESTION 1: DELIVERED ORDERS
# =========================================================

q1 = len(orders)

# =========================================================
# 8. QUESTION 2: NET GMV BY CITY
# =========================================================

gmv_by_city = (
    launch_orders.groupby("city_clean")["gmv"]
    .sum()
    .rename("delivered_gmv")
)

refund_by_city = (
    launch_refunds.groupby("city_clean")["gmv"]
    .sum()
    .rename("refund_gmv")
)

city_gmv = pd.concat(
    [gmv_by_city, refund_by_city],
    axis=1
).fillna(0)

# Refund GMV is negative in the raw file.
city_gmv["net_gmv"] = (
    city_gmv["delivered_gmv"] + city_gmv["refund_gmv"]
)

city_gmv = city_gmv.sort_values("net_gmv", ascending=False)

# =========================================================
# 9. QUESTION 3: NIGHT ORDER SHARE
# =========================================================

night_share = (
    (launch_orders["day_type"] == "Night").mean() * 100
)

# =========================================================
# 10. QUESTION 4: AVERAGE ORDER VALUE
# =========================================================

aov = (
    launch_orders.groupby("day_type")["gmv"]
    .mean()
)

# =========================================================
# 11. QUESTION 5: ON-TIME PERCENTAGE
# =========================================================

launch_orders["on_time"] = (
    launch_orders["delivered_minutes"]
    <= launch_orders["promised_minutes"]
)

on_time = (
    launch_orders.groupby("day_type")["on_time"]
    .mean() * 100
)

# =========================================================
# 12. QUESTION 6: CONTRIBUTION MARGIN
# =========================================================

# Values calculated in section 6.

# =========================================================
# 13. QUESTION 7: WORST NIGHT CITY
# =========================================================

worst_city = city_night["cm_per_order"].idxmin()
worst_city_cm = city_night.loc[worst_city, "cm_per_order"]

# =========================================================
# 14. QUESTION 8: NIGHT REPEAT RATE
# =========================================================

customer_night_orders = (
    night_orders.groupby("customer_id")
    .size()
)

customers_with_night = len(customer_night_orders)

repeat_customers = int(
    (customer_night_orders >= 2).sum()
)

night_repeat_rate = (
    repeat_customers / customers_with_night * 100
    if customers_with_night else np.nan
)

# =========================================================
# 15. QUESTION 9: REFUND RATE
# =========================================================

refunds_by_type = (
    launch_refunds.groupby("day_type")["gmv"]
    .sum()
    .abs()
)

gmv_by_type = (
    launch_orders.groupby("day_type")["gmv"]
    .sum()
)

refund_rate = (
    refunds_by_type / gmv_by_type * 100
)

# =========================================================
# 16. QUESTION 10 AND 11: AUDIT METRICS
# =========================================================

with open(
    PROCESSED / "data_quality_audit.json",
    encoding="utf-8"
) as file:
    audit = json.load(file)

duplicate_rows_removed = audit["duplicate_order_rows_removed"]
utc_timestamp_rows = audit["utc_timestamp_rows"]

# =========================================================
# 17. QUESTION 12: EXPERIMENT
# =========================================================

assignments["experiment_group"] = (
    assignments["experiment_group"].astype(str).str.strip()
)

# Count unique assigned users per group.
assigned_users = (
    assignments.groupby("experiment_group")["customer_id"]
    .nunique()
)

experiment_orders = night_orders.merge(
    assignments[["customer_id", "experiment_group"]],
    on="customer_id",
    how="inner",
    validate="many_to_one"
)

experiment_night_orders = (
    experiment_orders.groupby("experiment_group")
    .size()
)

experiment_results = pd.concat(
    [
        assigned_users.rename("assigned_users"),
        experiment_night_orders.rename("night_orders")
    ],
    axis=1
).fillna(0)

experiment_results["night_orders_per_user"] = (
    experiment_results["night_orders"]
    / experiment_results["assigned_users"]
)

free_rate = experiment_results.loc[
    "free_delivery", "night_orders_per_user"
]

control_rate = experiment_results.loc[
    "control", "night_orders_per_user"
]

experiment_lift = (
    (free_rate / control_rate - 1) * 100
    if control_rate else np.nan
)

# =========================================================
# 18. PRINT ANSWERS
# =========================================================

print("\n" + "=" * 65)
print("ANSWERS TO THE 12 BUSINESS QUESTIONS")
print("=" * 65)

print("\nQ1. Cleaned delivered orders:", q1)

print("\nQ2. Net GMV by city:")
print(city_gmv.round(2))

print("\nQ3. Night order share:", round(night_share, 2), "%")

print("\nQ4. Average order value:")
print(aov.round(2))

print("\nQ5. On-time percentage:")
print(on_time.round(2))

print("\nQ6. Contribution margin per order:")
print("Night: Rs.", round(night_cm_per_order, 2))
print("Day:   Rs.", round(day_cm_per_order, 2))

print("\nQ7. Most negative night city:")
print(worst_city, "Rs.", round(worst_city_cm, 2))

print("\nQ8. Night repeat rate:")
print("Customers with night orders:", customers_with_night)
print("Repeat customers:", repeat_customers)
print(round(night_repeat_rate, 2), "%")

print("\nQ9. Refund rate:")
print(refund_rate.round(2))

print("\nQ10. Duplicate order rows removed:",
      duplicate_rows_removed)

print("\nQ11. UTC-stamped raw rows:",
      utc_timestamp_rows)

print("\nQ12. Experiment:")
print(experiment_results.round(4))
print("Free-delivery lift:", round(experiment_lift, 2), "%")

# =========================================================
# 19. SAVE OUTPUT TABLES
# =========================================================

city_gmv.to_csv(REPORTS / "net_gmv_by_city.csv")
city_night.to_csv(REPORTS / "night_margin_by_city.csv")
experiment_results.to_csv(REPORTS / "experiment_results.csv")

summary = {
    "Q1_delivered_orders": int(q1),
    "Q3_night_order_share_pct": round(float(night_share), 4),
    "Q4_night_aov": round(float(aov.get("Night", np.nan)), 2),
    "Q4_day_aov": round(float(aov.get("Day", np.nan)), 2),
    "Q5_night_on_time_pct": round(float(on_time.get("Night", np.nan)), 4),
    "Q5_day_on_time_pct": round(float(on_time.get("Day", np.nan)), 4),
    "Q6_night_cm_per_order": round(float(night_cm_per_order), 2),
    "Q6_day_cm_per_order": round(float(day_cm_per_order), 2),
    "Q7_worst_city": str(worst_city),
    "Q7_worst_city_cm": round(float(worst_city_cm), 2),
    "Q8_night_repeat_rate_pct": round(float(night_repeat_rate), 4),
    "Q10_duplicate_rows_removed": int(duplicate_rows_removed),
    "Q11_utc_rows": int(utc_timestamp_rows),
    "Q12_free_orders_per_user": round(float(free_rate), 6),
    "Q12_control_orders_per_user": round(float(control_rate), 6),
    "Q12_lift_pct": round(float(experiment_lift), 4),
    "night_store_cost_total": round(float(total_night_store_cost), 2),
    "night_orders": int(night_count),
    "day_orders": int(day_count)
}

with open(
    REPORTS / "business_analysis_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\nSaved analysis outputs in reports/")
print("BUSINESS ANALYSIS COMPLETED")
