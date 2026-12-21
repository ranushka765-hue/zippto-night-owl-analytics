
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ============================================================
# 1. LOAD DATA
# ============================================================

BASE = Path(__file__).resolve().parents[1]

orders = pd.read_csv(
    BASE / "data/processed/orders_clean.csv"
)

assignments = pd.read_csv(
    BASE / "data/raw/experiment_assignment.csv"
)

rider_costs = pd.read_csv(
    BASE / "data/raw/cost_rider_by_hour.csv"
)

with open(BASE / "data/raw/cost_sheet.json", "r") as f:
    cost_sheet = json.load(f)

# ============================================================
# 2. PARAMETERS
# ============================================================

GROSS_MARGIN = cost_sheet["gross_margin_on_goods"]
PACKAGING_COST = cost_sheet["packaging_cost_per_order"]

N_BOOTSTRAP = 10000
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# ============================================================
# 3. VALIDATE ASSIGNMENTS
# ============================================================

assignments = assignments[
    ["customer_id", "experiment_group"]
].drop_duplicates()

if assignments["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer assignments found.")

# ============================================================
# 4. SELECT NIGHT ORDERS AFTER LAUNCH
# ============================================================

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
    raise ValueError("Some orders have no experiment assignment.")

# ============================================================
# 5. CALCULATE VARIABLE CONTRIBUTION PER ORDER
# ============================================================

night = night.merge(
    rider_costs,
    left_on="hour_ist",
    right_on="hour",
    how="left",
    validate="many_to_one"
)

if night["rider_cost_per_order"].isna().any():
    raise ValueError("Missing rider cost.")

night["variable_contribution"] = (
    GROSS_MARGIN * (night["gmv"] - night["discount"])
    + night["delivery_fee"]
    - night["rider_cost_per_order"]
    - PACKAGING_COST
)

# ============================================================
# 6. BUILD ONE ROW PER ASSIGNED CUSTOMER
# ============================================================

customer_data = assignments[
    ["customer_id", "experiment_group"]
].copy()

customer_margin = (
    night.groupby("customer_id")["variable_contribution"]
    .sum()
    .rename("variable_contribution")
    .reset_index()
)

customer_data = customer_data.merge(
    customer_margin,
    on="customer_id",
    how="left"
)

customer_data["variable_contribution"] = (
    customer_data["variable_contribution"].fillna(0)
)

control = customer_data.loc[
    customer_data["experiment_group"] == "control",
    "variable_contribution"
].to_numpy()

free = customer_data.loc[
    customer_data["experiment_group"] == "free_delivery",
    "variable_contribution"
].to_numpy()

# ============================================================
# 7. OBSERVED DIFFERENCE
# ============================================================

control_mean = control.mean()
free_mean = free.mean()

observed_difference = free_mean - control_mean

relative_lift = (
    observed_difference / control_mean * 100
    if control_mean != 0 else np.nan
)

# ============================================================
# 8. CUSTOMER-LEVEL BOOTSTRAP
# ============================================================

bootstrap_differences = np.empty(N_BOOTSTRAP)

for i in range(N_BOOTSTRAP):

    control_sample = rng.choice(
        control,
        size=len(control),
        replace=True
    )

    free_sample = rng.choice(
        free,
        size=len(free),
        replace=True
    )

    bootstrap_differences[i] = (
        free_sample.mean() - control_sample.mean()
    )

ci_low, ci_high = np.percentile(
    bootstrap_differences,
    [2.5, 97.5]
)

# ============================================================
# 9. WELCH TEST
# ============================================================

welch_result = stats.ttest_ind(
    free,
    control,
    equal_var=False
)

# ============================================================
# 10. ADD SHARED FIXED COST ALLOCATION
# ============================================================

store_cost = cost_sheet[
    "night_store_cost_per_store_per_night_inr"
]

stores = pd.read_csv(
    BASE / "data/raw/stores.csv"
)

night_enabled_count = (
    stores["night_enabled"]
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
    .sum()
)

calendar_nights = 56

total_fixed_cost = (
    night_enabled_count
    * calendar_nights
    * store_cost
)

total_users = len(customer_data)

fixed_cost_per_user = (
    total_fixed_cost / total_users
)

control_fully_loaded = (
    control_mean - fixed_cost_per_user
)

free_fully_loaded = (
    free_mean - fixed_cost_per_user
)

# ============================================================
# 11. SAVE RESULTS
# ============================================================

results = {
    "control_assigned_users": int(len(control)),
    "free_delivery_assigned_users": int(len(free)),
    "control_variable_contribution_per_user": float(control_mean),
    "free_variable_contribution_per_user": float(free_mean),
    "observed_contribution_difference_per_user": float(
        observed_difference
    ),
    "relative_lift_percent": float(relative_lift),
    "bootstrap_95_ci_lower": float(ci_low),
    "bootstrap_95_ci_upper": float(ci_high),
    "welch_p_value": float(welch_result.pvalue),
    "bootstrap_resamples": N_BOOTSTRAP,
    "fixed_store_cost_total": float(total_fixed_cost),
    "fixed_store_cost_per_assigned_user": float(
        fixed_cost_per_user
    ),
    "control_fully_loaded_contribution_per_user": float(
        control_fully_loaded
    ),
    "free_fully_loaded_contribution_per_user": float(
        free_fully_loaded
    ),
    "fully_loaded_difference_per_user": float(
        free_fully_loaded - control_fully_loaded
    )
}

output_dir = BASE / "reports"
output_dir.mkdir(exist_ok=True)

with open(
    output_dir / "experiment_margin_statistics.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

# ============================================================
# 12. PRINT RESULTS
# ============================================================

print("=" * 65)
print("EXPERIMENT CONTRIBUTION MARGIN STATISTICAL VALIDATION")
print("=" * 65)

print("\nASSIGNED USERS")
print("Control:", len(control))
print("Free delivery:", len(free))

print("\nVARIABLE CONTRIBUTION PER ASSIGNED USER")
print("Control: ₹", round(control_mean, 2))
print("Free delivery: ₹", round(free_mean, 2))

print(
    "Observed difference: ₹",
    round(observed_difference, 2)
)

print("\n95% BOOTSTRAP CONFIDENCE INTERVAL")
print("Lower: ₹", round(ci_low, 2))
print("Upper: ₹", round(ci_high, 2))

print("\nWELCH TEST")
print("p-value:", welch_result.pvalue)

print("\nSHARED FIXED COST")
print("Night-enabled stores:", night_enabled_count)
print("Calendar nights:", calendar_nights)
print("Total fixed cost: ₹", total_fixed_cost)
print("Fixed cost per assigned user: ₹", round(fixed_cost_per_user, 2))

print("\nFULLY LOADED CONTRIBUTION PER USER")
print("Control: ₹", round(control_fully_loaded, 2))
print("Free delivery: ₹", round(free_fully_loaded, 2))

print(
    "Difference: ₹",
    round(free_fully_loaded - control_fully_loaded, 2)
)

print("\nSTATISTICAL INTERPRETATION")

if ci_low > 0 or ci_high < 0:
    print("The 95% confidence interval excludes zero.")
    print("There is evidence of a contribution difference.")
else:
    print("The 95% confidence interval includes zero.")
    print("The contribution difference is not statistically conclusive.")

print("\nFILE SAVED:")
print("reports/experiment_margin_statistics.json")

print("\nSTATISTICAL VALIDATION COMPLETED")
