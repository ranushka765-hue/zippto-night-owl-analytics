
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

rng = np.random.default_rng(42)
BOOTSTRAPS = 20000

# Load data
orders = pd.read_csv(PROCESSED / "orders_clean.csv")
assignments = pd.read_csv(RAW / "experiment_assignment.csv")

orders["created_at_ist"] = pd.to_datetime(
    orders["created_at_ist"], utc=True
).dt.tz_convert("Asia/Kolkata")

assignments["assigned_at"] = pd.to_datetime(
    assignments["assigned_at"]
).dt.tz_localize("Asia/Kolkata")

launch = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")

# Only orders after assignment and within the experiment period.
orders = orders.merge(
    assignments[["customer_id", "experiment_group", "assigned_at"]],
    on="customer_id",
    how="inner",
    validate="many_to_one"
)

orders = orders[
    (orders["created_at_ist"] >= launch)
    & (orders["created_at_ist"] >= orders["assigned_at"])
].copy()

orders["hour"] = orders["created_at_ist"].dt.hour
orders["is_night"] = orders["hour"].between(0, 3)

night_orders = orders[orders["is_night"]].copy()

# Create one row for EVERY assigned user, including users with zero orders.
users = assignments[
    ["customer_id", "experiment_group"]
].drop_duplicates().copy()

user_metrics = (
    night_orders.groupby("customer_id")
    .agg(
        night_orders=("order_id", "count"),
        night_gmv=("gmv", "sum"),
        night_aov=("gmv", "mean")
    )
)

users = users.merge(
    user_metrics,
    on="customer_id",
    how="left"
)

users["night_orders"] = users["night_orders"].fillna(0)
users["night_gmv"] = users["night_gmv"].fillna(0)
users["converted"] = (users["night_orders"] > 0).astype(int)

free = users[
    users["experiment_group"] == "free_delivery"
].copy()

control = users[
    users["experiment_group"] == "control"
].copy()

# Bootstrap difference in means and relative lift.
def bootstrap_difference(a, b, iterations=BOOTSTRAPS):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    differences = np.empty(iterations)
    lifts = np.empty(iterations)

    for i in range(iterations):
        sample_a = rng.choice(a, size=len(a), replace=True)
        sample_b = rng.choice(b, size=len(b), replace=True)

        mean_a = sample_a.mean()
        mean_b = sample_b.mean()

        differences[i] = mean_a - mean_b
        lifts[i] = (
            (mean_a / mean_b - 1) * 100
            if mean_b > 0 else np.nan
        )

    return {
        "difference": differences.mean(),
        "difference_ci_low": np.percentile(differences, 2.5),
        "difference_ci_high": np.percentile(differences, 97.5),
        "lift": (a.mean() / b.mean() - 1) * 100,
        "lift_ci_low": np.nanpercentile(lifts, 2.5),
        "lift_ci_high": np.nanpercentile(lifts, 97.5)
    }

# 1. Night orders per assigned user.
frequency = bootstrap_difference(
    free["night_orders"],
    control["night_orders"]
)

# Welch test on user-level order counts.
frequency_test = stats.ttest_ind(
    free["night_orders"],
    control["night_orders"],
    equal_var=False
)

# 2. Night conversion rate per assigned user.
conversion = bootstrap_difference(
    free["converted"],
    control["converted"]
)

conversion_test = stats.ttest_ind(
    free["converted"],
    control["converted"],
    equal_var=False
)

# 3. Average order value among night buyers.
# Use each buyer's own average AOV to avoid treating repeat
# orders from the same customer as independent observations.
free_buyer_aov = free.loc[
    free["night_orders"] > 0, "night_aov"
].dropna()

control_buyer_aov = control.loc[
    control["night_orders"] > 0, "night_aov"
].dropna()

aov_difference = bootstrap_difference(
    free_buyer_aov,
    control_buyer_aov
)

aov_test = stats.ttest_ind(
    free_buyer_aov,
    control_buyer_aov,
    equal_var=False
)

# 4. Weekly frequency to inspect novelty / persistence.
night_orders["week"] = (
    night_orders["created_at_ist"]
    .dt.to_period("W")
    .astype(str)
)

weekly_counts = (
    night_orders.groupby(
        ["experiment_group", "week"]
    ).size().unstack(fill_value=0)
)

weekly_users = assignments.groupby(
    "experiment_group"
)["customer_id"].nunique()

weekly_rates = weekly_counts.div(
    weekly_users, axis=0
)

weekly_rates = weekly_rates.T.reset_index()
weekly_rates.columns.name = None

# 5. Pre-launch baseline check.
all_orders = pd.read_csv(PROCESSED / "orders_clean.csv")

all_orders["created_at_ist"] = pd.to_datetime(
    all_orders["created_at_ist"], utc=True
).dt.tz_convert("Asia/Kolkata")

prelaunch = all_orders[
    all_orders["created_at_ist"] < launch
].merge(
    assignments[["customer_id", "experiment_group"]],
    on="customer_id",
    how="inner"
)

baseline_counts = (
    prelaunch.groupby("customer_id")
    .size()
    .rename("prelaunch_orders")
)

baseline = assignments[
    ["customer_id", "experiment_group"]
].merge(
    baseline_counts,
    on="customer_id",
    how="left"
)

baseline["prelaunch_orders"] = (
    baseline["prelaunch_orders"].fillna(0)
)

baseline_free = baseline.loc[
    baseline["experiment_group"] == "free_delivery",
    "prelaunch_orders"
]

baseline_control = baseline.loc[
    baseline["experiment_group"] == "control",
    "prelaunch_orders"
]

baseline_test = stats.ttest_ind(
    baseline_free,
    baseline_control,
    equal_var=False
)

# Print results.
print("=" * 65)
print("EXPERIMENT STATISTICAL VALIDATION")
print("=" * 65)

print("\nAssigned users:")
print("Free delivery:", len(free))
print("Control:", len(control))

print("\n1. NIGHT ORDERS PER ASSIGNED USER")
print("Free:", round(free["night_orders"].mean(), 5))
print("Control:", round(control["night_orders"].mean(), 5))
print("Lift:", round(frequency["lift"], 2), "%")
print(
    "95% bootstrap lift CI:",
    round(frequency["lift_ci_low"], 2),
    "to",
    round(frequency["lift_ci_high"], 2),
    "%"
)
print("Welch p-value:", frequency_test.pvalue)

print("\n2. NIGHT CONVERSION RATE")
print("Free:", round(free["converted"].mean() * 100, 2), "%")
print("Control:", round(control["converted"].mean() * 100, 2), "%")
print("Difference:", round(conversion["difference"] * 100, 2), "percentage points")
print("Welch p-value:", conversion_test.pvalue)

print("\n3. AVERAGE NIGHT AOV AMONG BUYERS")
print("Free:", round(free_buyer_aov.mean(), 2))
print("Control:", round(control_buyer_aov.mean(), 2))
print("Difference:", round(aov_difference["difference"], 2))
print("95% bootstrap difference CI:",
      round(aov_difference["difference_ci_low"], 2),
      "to",
      round(aov_difference["difference_ci_high"], 2))
print("Welch p-value:", aov_test.pvalue)

print("\n4. WEEKLY NIGHT ORDERS PER ASSIGNED USER")
print(weekly_rates.to_string(index=False))

print("\n5. PRE-LAUNCH RANDOMIZATION BALANCE CHECK")
print("Free pre-launch orders/user:", round(baseline_free.mean(), 5))
print("Control pre-launch orders/user:", round(baseline_control.mean(), 5))
print("Welch p-value:", baseline_test.pvalue)

print("\nEXPERIMENT STATISTICS COMPLETED")

# Save results.
weekly_rates.to_csv(
    REPORTS / "experiment_weekly_trend.csv",
    index=False
)

summary = {
    "free_night_orders_per_user": float(free["night_orders"].mean()),
    "control_night_orders_per_user": float(control["night_orders"].mean()),
    "night_order_frequency_lift_pct": float(frequency["lift"]),
    "frequency_lift_ci_low": float(frequency["lift_ci_low"]),
    "frequency_lift_ci_high": float(frequency["lift_ci_high"]),
    "frequency_welch_p_value": float(frequency_test.pvalue),
    "free_night_conversion_pct": float(free["converted"].mean() * 100),
    "control_night_conversion_pct": float(control["converted"].mean() * 100),
    "conversion_welch_p_value": float(conversion_test.pvalue),
    "free_night_aov": float(free_buyer_aov.mean()),
    "control_night_aov": float(control_buyer_aov.mean()),
    "aov_welch_p_value": float(aov_test.pvalue),
    "baseline_welch_p_value": float(baseline_test.pvalue)
}

pd.Series(summary).to_json(
    REPORTS / "experiment_statistics.json",
    indent=4
)
