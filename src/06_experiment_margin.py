
import json
from pathlib import Path

import pandas as pd

# ============================================================
# 1. PROJECT PATHS AND DATA LOADING
# ============================================================

BASE = Path(__file__).resolve().parents[1]

orders = pd.read_csv(
    BASE / "data/processed/orders_clean.csv"
)

assignments = pd.read_csv(
    BASE / "data/raw/experiment_assignment.csv"
)

stores = pd.read_csv(
    BASE / "data/raw/stores.csv"
)

rider_costs = pd.read_csv(
    BASE / "data/raw/cost_rider_by_hour.csv"
)

with open(BASE / "data/raw/cost_sheet.json", "r") as f:
    cost_sheet = json.load(f)


# ============================================================
# 2. COST PARAMETERS
# ============================================================

GROSS_MARGIN = cost_sheet["gross_margin_on_goods"]

PACKAGING_COST = cost_sheet["packaging_cost_per_order"]

STORE_NIGHT_COST = cost_sheet[
    "night_store_cost_per_store_per_night_inr"
]

LAUNCH_DATE = pd.Timestamp("2026-09-28").date()


# ============================================================
# 3. EXPERIMENT ASSIGNMENT VALIDATION
# ============================================================

assignments = assignments[
    ["customer_id", "experiment_group"]
].drop_duplicates()

if assignments["customer_id"].duplicated().any():
    raise ValueError(
        "A customer has multiple experiment assignments."
    )

valid_groups = {"control", "free_delivery"}

if not set(assignments["experiment_group"].unique()).issubset(
    valid_groups
):
    raise ValueError("Unexpected experiment group found.")

user_counts = (
    assignments.groupby("experiment_group")["customer_id"]
    .nunique()
)

if not valid_groups.issubset(set(user_counts.index)):
    raise ValueError(
        "Control or free_delivery group is missing."
    )

total_assigned_users = int(user_counts.sum())


# ============================================================
# 4. PREPARE NIGHT ORDERS
# ============================================================

orders["created_at_ist"] = (
    pd.to_datetime(
        orders["created_at_ist"],
        utc=True
    ).dt.tz_convert("Asia/Kolkata")
)

orders["store_date"] = (
    orders["created_at_ist"].dt.date
)

night = orders[
    (orders["since_launch"] == True)
    & (orders["hour_ist"].between(0, 3))
].copy()

night = night.merge(
    assignments,
    on="customer_id",
    how="left",
    validate="many_to_one"
)

if night["experiment_group"].isna().any():
    raise ValueError(
        "Some night orders have no experiment assignment."
    )

if night.empty:
    raise ValueError(
        "No launch-period night orders found."
    )


# ============================================================
# 5. IDENTIFY NIGHT-ENABLED STORES
# ============================================================

stores["night_enabled"] = (
    stores["night_enabled"]
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
)

night_stores = stores[
    stores["night_enabled"]
].copy()

night_store_ids = set(night_stores["store_id"])

invalid_stores = (
    set(night["store_id"]) - night_store_ids
)

if invalid_stores:
    raise ValueError(
        f"Night orders found at non-night-enabled stores: "
        f"{invalid_stores}"
    )


# ============================================================
# 6. RIDER COST AND VARIABLE CONTRIBUTION
# ============================================================

night = night.merge(
    rider_costs,
    left_on="hour_ist",
    right_on="hour",
    how="left",
    validate="many_to_one"
)

if night["rider_cost_per_order"].isna().any():
    raise ValueError(
        "Rider cost missing for one or more orders."
    )

# Net revenue:
# 22% * (GMV - discount) + delivery fee

night["net_revenue"] = (
    GROSS_MARGIN * (night["gmv"] - night["discount"])
    + night["delivery_fee"]
)

# Variable contribution:
# Net revenue - rider cost - packaging cost

night["variable_contribution"] = (
    night["net_revenue"]
    - night["rider_cost_per_order"]
    - PACKAGING_COST
)


# ============================================================
# 7. ACTIVE STORE-NIGHT COST ALLOCATION
# ============================================================

store_night_counts = (
    night.groupby(["store_id", "store_date"])
    .size()
    .rename("orders_at_store_night")
    .reset_index()
)

night = night.merge(
    store_night_counts,
    on=["store_id", "store_date"],
    how="left",
    validate="many_to_one"
)

# Operational allocation:
# Divide each active store-night's fixed cost by its orders.

night["allocated_store_cost"] = (
    STORE_NIGHT_COST
    / night["orders_at_store_night"]
)

night["contribution_after_active_store_cost"] = (
    night["variable_contribution"]
    - night["allocated_store_cost"]
)


# ============================================================
# 8. COMPLETE STORE-NIGHT CALENDAR
# ============================================================

last_date = max(night["store_date"])

calendar_dates = pd.date_range(
    start=LAUNCH_DATE,
    end=last_date,
    freq="D"
).date

all_store_nights = pd.MultiIndex.from_product(
    [
        night_stores["store_id"],
        calendar_dates
    ],
    names=["store_id", "store_date"]
).to_frame(index=False)

all_store_nights = all_store_nights.merge(
    store_night_counts,
    on=["store_id", "store_date"],
    how="left"
)

all_store_nights["orders_at_store_night"] = (
    all_store_nights["orders_at_store_night"].fillna(0)
)

active_store_nights = all_store_nights[
    all_store_nights["orders_at_store_night"] > 0
]

zero_order_store_nights = all_store_nights[
    all_store_nights["orders_at_store_night"] == 0
]

active_fixed_cost = (
    len(active_store_nights) * STORE_NIGHT_COST
)

idle_fixed_cost = (
    len(zero_order_store_nights) * STORE_NIGHT_COST
)

total_fixed_cost = (
    active_fixed_cost + idle_fixed_cost
)


# ============================================================
# 9. EXPERIMENT GROUP CONTRIBUTION MARGIN
# ============================================================

results = []

for group in ["control", "free_delivery"]:

    group_orders = night[
        night["experiment_group"] == group
    ].copy()

    assigned_users = int(user_counts[group])

    order_count = len(group_orders)

    variable_total = (
        group_orders["variable_contribution"].sum()
    )

    # IMPORTANT:
    # Shared fixed store costs are allocated by assigned users,
    # NOT by order volume. This avoids penalizing the group
    # merely because it generated more orders.

    fixed_cost_share = (
        total_fixed_cost
        * assigned_users
        / total_assigned_users
    )

    fully_loaded_margin = (
        variable_total - fixed_cost_share
    )

    results.append({

        "experiment_group": group,

        "assigned_users": assigned_users,

        "night_orders": order_count,

        "orders_per_assigned_user": (
            order_count / assigned_users
        ),

        "average_night_aov": (
            group_orders["gmv"].mean()
            if order_count else 0
        ),

        "average_delivery_fee": (
            group_orders["delivery_fee"].mean()
            if order_count else 0
        ),

        "zero_delivery_fee_order_share": (
            (group_orders["delivery_fee"] == 0).mean()
            if order_count else 0
        ),

        "variable_contribution_total": (
            variable_total
        ),

        "shared_fixed_store_cost_share": (
            fixed_cost_share
        ),

        "fully_loaded_contribution": (
            fully_loaded_margin
        ),

        "contribution_per_assigned_user": (
            fully_loaded_margin / assigned_users
        ),

        "contribution_per_night_order": (
            fully_loaded_margin / order_count
            if order_count else 0
        ),

        "operational_contribution_after_active_store_cost": (
            group_orders[
                "contribution_after_active_store_cost"
            ].sum()
        )
    })

summary = pd.DataFrame(results)


# ============================================================
# 10. OVERALL NIGHT PROGRAM ECONOMICS
# ============================================================

total_variable_contribution = (
    night["variable_contribution"].sum()
)

overall_contribution = (
    total_variable_contribution - total_fixed_cost
)

overall = {

    "launch_date": str(LAUNCH_DATE),

    "last_order_date": str(last_date),

    "night_orders": int(len(night)),

    "night_enabled_stores": int(len(night_stores)),

    "calendar_nights": int(len(calendar_dates)),

    "total_store_nights": int(len(all_store_nights)),

    "active_store_nights": int(len(active_store_nights)),

    "zero_order_store_nights": int(
        len(zero_order_store_nights)
    ),

    "active_store_fixed_cost": float(active_fixed_cost),

    "idle_store_fixed_cost": float(idle_fixed_cost),

    "total_night_store_fixed_cost": float(total_fixed_cost),

    "total_night_variable_contribution": float(
        total_variable_contribution
    ),

    "total_night_contribution_after_all_store_costs": float(
        overall_contribution
    )
}


# ============================================================
# 11. SAVE OUTPUT FILES
# ============================================================

output_dir = BASE / "reports"

output_dir.mkdir(exist_ok=True)

summary.to_csv(
    output_dir / "experiment_margin_results.csv",
    index=False
)

with open(
    output_dir / "experiment_margin_overall.json",
    "w"
) as f:
    json.dump(overall, f, indent=4)


# ============================================================
# 12. PRINT RESULTS
# ============================================================

pd.set_option("display.max_columns", None)

pd.set_option("display.width", 240)

print("=" * 70)

print("EXPERIMENT CONTRIBUTION MARGIN ANALYSIS")

print("=" * 70)

print("\nGROUP COMPARISON")

print(summary.round(4).to_string(index=False))

print("\nSTORE-NIGHT COST AUDIT")

for key, value in overall.items():

    print(f"{key}: {value}")


# ============================================================
# 13. FREE DELIVERY VS CONTROL
# ============================================================

free = summary[
    summary["experiment_group"] == "free_delivery"
].iloc[0]

control = summary[
    summary["experiment_group"] == "control"
].iloc[0]

print("\nFREE DELIVERY VS CONTROL")

print(
    "Orders per assigned user difference:",
    round(
        free["orders_per_assigned_user"]
        - control["orders_per_assigned_user"],
        4
    )
)

print(
    "Variable contribution per assigned user difference:",
    round(
        free["variable_contribution_total"]
        / free["assigned_users"]
        - control["variable_contribution_total"]
        / control["assigned_users"],
        2
    )
)

print(
    "Fully loaded contribution per assigned user difference:",
    round(
        free["contribution_per_assigned_user"]
        - control["contribution_per_assigned_user"],
        2
    )
)

print(
    "Contribution per night order difference:",
    round(
        free["contribution_per_night_order"]
        - control["contribution_per_night_order"],
        2
    )
)

print(
    "Total contribution difference:",
    round(
        free["fully_loaded_contribution"]
        - control["fully_loaded_contribution"],
        2
    )
)


# ============================================================
# 14. FINAL VALIDATION
# ============================================================

assert len(night) == 29343, (
    "Night order count differs from the previously validated result."
)

assert len(night_stores) == 16, (
    "Expected 16 night-enabled stores."
)

assert len(calendar_dates) == 56, (
    "Expected 56 calendar nights."
)

assert abs(
    summary["shared_fixed_store_cost_share"].sum()
    - total_fixed_cost
) < 0.01, (
    "Fixed store cost allocation does not reconcile."
)

print("\nFILES SAVED:")

print("reports/experiment_margin_results.csv")

print("reports/experiment_margin_overall.json")

print("\nALL VALIDATIONS PASSED")

print("\nEXPERIMENT MARGIN ANALYSIS COMPLETED")


