
import pandas as pd
import json
from pathlib import Path

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

TIMEZONE = "Asia/Kolkata"

# --------------------------------------------------
# 2. LOAD RAW DATA
# --------------------------------------------------

orders = pd.read_csv(RAW / "orders.csv", dtype={"order_id": str})

raw_count = len(orders)

print("=" * 55)
print("ZIP PTO - DATA CLEANING")
print("=" * 55)

print("Raw rows:", raw_count)

# --------------------------------------------------
# 3. COUNT RAW DATA QUALITY ISSUES
# --------------------------------------------------

exact_duplicates = int(orders.duplicated().sum())

duplicate_id_rows = int(
    orders["order_id"].duplicated().sum()
)

utc_rows = int(
    orders["created_at"].astype(str).str.endswith("Z").sum()
)

print("Exact duplicate rows:", exact_duplicates)
print("Duplicate order rows:", duplicate_id_rows)
print("UTC-stamped raw rows:", utc_rows)

# --------------------------------------------------
# 4. NORMALIZE CITY NAMES
# --------------------------------------------------

city_mapping = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",

    "mumbai": "Mumbai",
    "bombay": "Mumbai",

    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",

    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad"
}

orders["city_clean"] = (
    orders["city"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

if orders["city_clean"].isna().any():
    unknown = orders.loc[
        orders["city_clean"].isna(), "city"
    ].unique()

    raise ValueError(f"Unknown city names found: {unknown}")

# --------------------------------------------------
# 5. CONVERT ALL TIMESTAMPS TO IST
# --------------------------------------------------

def convert_to_ist(value):
    if pd.isna(value):
        return pd.NaT

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is not None:
        return timestamp.tz_convert(TIMEZONE)

    return timestamp.tz_localize(TIMEZONE)


orders["created_at_ist"] = (
    orders["created_at"].apply(convert_to_ist)
)

# --------------------------------------------------
# 6. VERIFY DUPLICATE ORDER IDS
# --------------------------------------------------

# Rows with the same order ID should represent the same
# actual order after city and timestamp normalization.

comparison_columns = [
    "customer_id",
    "store_id",
    "rider_id",
    "status",
    "gmv",
    "discount",
    "delivery_fee",
    "promo_code",
    "promised_minutes",
    "delivered_minutes",
    "is_test",
    "city_clean",
    "created_at_ist"
]

duplicate_data = orders[
    orders["order_id"].duplicated(keep=False)
]

conflict_counts = (
    duplicate_data
    .groupby("order_id")[comparison_columns]
    .nunique(dropna=False)
)

conflicting_ids = conflict_counts[
    (conflict_counts > 1).any(axis=1)
]

if len(conflicting_ids) > 0:
    print("\nConflicting duplicate IDs:", len(conflicting_ids))
    print(conflicting_ids.head(10))
    raise ValueError(
        "Some duplicate IDs have conflicting business data. "
        "Cleaning stopped to prevent incorrect deletion."
    )

print("\nDuplicate ID verification: PASSED")

# --------------------------------------------------
# 7. REMOVE DUPLICATE ORDER ROWS
# --------------------------------------------------

# Prefer app records when both app and legacy_pos
# versions of the same order exist.

orders["_priority"] = (
    orders["source_system"]
    .astype(str)
    .str.lower()
    .map({"app": 0, "legacy_pos": 1})
    .fillna(2)
)

orders = orders.sort_values(
    ["order_id", "_priority"]
)

orders_deduplicated = orders.drop_duplicates(
    subset="order_id",
    keep="first"
).copy()

duplicate_rows_removed = (
    raw_count - len(orders_deduplicated)
)

print("Duplicate rows removed:", duplicate_rows_removed)

# --------------------------------------------------
# 8. SEPARATE DELIVERED ORDERS, REFUNDS AND OTHERS
# --------------------------------------------------

orders_deduplicated["status"] = (
    orders_deduplicated["status"]
    .astype(str)
    .str.upper()
    .str.strip()
)

orders_deduplicated["is_test"] = (
    orders_deduplicated["is_test"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "yes"])
)

# Exclude test orders.
valid_orders = orders_deduplicated[
    ~orders_deduplicated["is_test"]
].copy()

# Keep delivered orders for the main analysis.
delivered = valid_orders[
    valid_orders["status"] == "DELIVERED"
].copy()

# Keep refunds separately.
refunds = valid_orders[
    valid_orders["status"] == "REFUNDED"
].copy()

# --------------------------------------------------
# 9. LINK REFUNDS TO ORIGINAL ORDERS
# --------------------------------------------------

refunds["base_order_id"] = (
    refunds["order_id"]
    .str.replace(r"-R$", "", regex=True)
)

original_lookup = (
    orders_deduplicated[
        [
            "order_id",
            "city_clean",
            "created_at_ist",
            "customer_id",
            "store_id"
        ]
    ]
    .drop_duplicates("order_id")
)

refunds = refunds.merge(
    original_lookup,
    left_on="base_order_id",
    right_on="order_id",
    how="left",
    suffixes=("_refund", "_original"),
    indicator=True
)

linked_refunds = int(
    (refunds["_merge"] == "both").sum()
)

unlinked_refunds = int(
    (refunds["_merge"] != "both").sum()
)

if unlinked_refunds > 0:
    raise ValueError(
        f"{unlinked_refunds} refunds could not be linked."
    )

# Use the ORIGINAL order's city and timestamp
# for refund analysis.
refunds["city_clean"] = refunds["city_clean_original"]
refunds["created_at_ist"] = refunds["created_at_ist_original"]

refunds = refunds.drop(
    columns=["_merge", "order_id_original"],
    errors="ignore"
)

print("Refund rows:", len(refunds))
print("Successfully linked refunds:", linked_refunds)

# --------------------------------------------------
# 10. ADD TIME AND LAUNCH FLAGS
# --------------------------------------------------

launch_date = pd.Timestamp(
    "2026-09-28 00:00:00",
    tz=TIMEZONE
)

for df in [delivered, refunds]:

    df["hour_ist"] = df["created_at_ist"].dt.hour

    df["day_type"] = df["hour_ist"].apply(
        lambda hour: "Night" if 0 <= hour < 4 else "Day"
    )

    df["since_launch"] = (
        df["created_at_ist"] >= launch_date
    )

# --------------------------------------------------
# 11. SAVE CLEANED DATA
# --------------------------------------------------

# Keep useful, understandable column names.
delivered = delivered.drop(
    columns=["_priority"],
    errors="ignore"
)

refunds = refunds.drop(
    columns=["_priority"],
    errors="ignore"
)

delivered.to_csv(
    PROCESSED / "orders_clean.csv",
    index=False
)

refunds.to_csv(
    PROCESSED / "refunds_clean.csv",
    index=False
)

# --------------------------------------------------
# 12. CREATE DATA QUALITY AUDIT
# --------------------------------------------------

audit = {
    "raw_order_rows": int(raw_count),
    "exact_duplicate_rows": int(exact_duplicates),
    "duplicate_order_rows_removed": int(duplicate_rows_removed),
    "utc_timestamp_rows": int(utc_rows),
    "unique_orders_after_deduplication": int(len(orders_deduplicated)),
    "test_orders_excluded": int(
        orders_deduplicated["is_test"].sum()
    ),
    "delivered_orders_after_cleaning": int(len(delivered)),
    "refund_rows": int(len(refunds)),
    "linked_refund_rows": int(linked_refunds),
    "unlinked_refund_rows": int(unlinked_refunds),
    "cities_after_cleaning": sorted(
        delivered["city_clean"].dropna().unique().tolist()
    )
}

with open(
    PROCESSED / "data_quality_audit.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(audit, file, indent=4)

print("\n===== FINAL CLEANING SUMMARY =====")

for key, value in audit.items():
    print(f"{key}: {value}")

print("\nSaved files:")
print("data/processed/orders_clean.csv")
print("data/processed/refunds_clean.csv")
print("data/processed/data_quality_audit.json")

print("\nDATA CLEANING COMPLETED")

