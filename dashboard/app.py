
from pathlib import Path
from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================================================
# 1. PAGE SETTINGS
# ==========================================================

st.set_page_config(
    page_title="Zippto | Night Owl Analytics",
    page_icon="🌙",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DATA = ROOT / "data" / "public" / "dashboard_aggregates.csv"

LAUNCH_DATE = date(2026, 9, 28)

st.title("🌙 Zippto — Night Owl Analytics")
st.caption(
    "Business performance, night-time demand "
    "and unit economics | India AI Open Round 2"
)


# ==========================================================
# 2. LOAD PUBLIC AGGREGATED DATA
# ==========================================================

@st.cache_data
def load_data():

    data = pd.read_csv(PUBLIC_DATA)

    required_columns = [
        "order_date",
        "city_clean",
        "hour_ist",
        "experiment_group",
        "orders",
        "gmv",
        "discount",
        "delivery_fee",
        "variable_contribution",
        "on_time_orders"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data["order_date"] = pd.to_datetime(
        data["order_date"],
        errors="coerce"
    ).dt.date

    numeric_columns = [
        "hour_ist",
        "orders",
        "gmv",
        "discount",
        "delivery_fee",
        "variable_contribution",
        "on_time_orders"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        ).fillna(0)

    data["is_night"] = data["hour_ist"].between(0, 3)

    return data


try:
    orders = load_data()

except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()


# ==========================================================
# 3. SIDEBAR FILTERS
# ==========================================================

st.sidebar.header("Dashboard Filters")

cities = (
    ["All"]
    + sorted(orders["city_clean"].dropna().unique().tolist())
)

selected_city = st.sidebar.selectbox(
    "Select City",
    cities
)

min_date = orders["order_date"].min()
max_date = orders["order_date"].max()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

time_segment = st.sidebar.selectbox(
    "Time Segment",
    [
        "All",
        "Day (04:00–23:59)",
        "Night (00:00–03:59)"
    ]
)

groups = (
    ["All"]
    + sorted(
        orders["experiment_group"]
        .dropna()
        .unique()
        .tolist()
    )
)

selected_group = st.sidebar.selectbox(
    "Experiment Group",
    groups
)


# ==========================================================
# 4. APPLY FILTERS
# ==========================================================

filtered = orders.copy()

if selected_city != "All":
    filtered = filtered[
        filtered["city_clean"] == selected_city
    ]

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

    start_date, end_date = date_range

    filtered = filtered[
        filtered["order_date"].between(
            start_date,
            end_date
        )
    ]

if time_segment == "Night (00:00–03:59)":

    filtered = filtered[
        filtered["is_night"]
    ]

elif time_segment == "Day (04:00–23:59)":

    filtered = filtered[
        ~filtered["is_night"]
    ]

if selected_group != "All":

    filtered = filtered[
        filtered["experiment_group"] == selected_group
    ]

if filtered.empty:

    st.warning(
        "No orders match the selected filters. "
        "Please change your selection."
    )
    st.stop()


# ==========================================================
# 5. KPI CALCULATIONS
# ==========================================================

total_orders = int(filtered["orders"].sum())

total_gmv = filtered["gmv"].sum()

total_discount = filtered["discount"].sum()

aov = (
    total_gmv / total_orders
    if total_orders else 0
)

variable_contribution = (
    filtered["variable_contribution"].sum()
)

contribution_per_order = (
    variable_contribution / total_orders
    if total_orders else 0
)

on_time_orders = filtered["on_time_orders"].sum()

on_time_rate = (
    on_time_orders / total_orders * 100
    if total_orders else 0
)


# ==========================================================
# 6. NIGHT STORE FIXED COST
# ==========================================================

night_store_fixed_cost = 0

if (
    isinstance(date_range, (tuple, list))
    and len(date_range) == 2
    and time_segment != "Day (04:00–23:59)"
):

    start_date, end_date = date_range

    effective_start = max(start_date, LAUNCH_DATE)

    if end_date >= effective_start:

        launch_nights = (
            end_date - effective_start
        ).days + 1

        selected_city_count = (
            1 if selected_city != "All" else 4
        )

        night_store_fixed_cost = (
            launch_nights
            * selected_city_count
            * 4
            * 2300
        )


# ==========================================================
# 7. BUSINESS PERFORMANCE
# ==========================================================

st.subheader("Business Performance")

k1, k2, k3 = st.columns(3)

k1.metric(
    "Delivered Orders",
    f"{total_orders:,}"
)

k2.metric(
    "Delivered GMV",
    f"₹{total_gmv:,.0f}"
)

k3.metric(
    "Average Order Value",
    f"₹{aov:,.2f}"
)

k4, k5, k6 = st.columns(3)

k4.metric(
    "Variable Contribution",
    f"₹{variable_contribution:,.0f}"
)

k5.metric(
    "Variable Contribution / Order",
    f"₹{contribution_per_order:,.2f}"
)

k6.metric(
    "On-time Delivery",
    f"{on_time_rate:.2f}%"
)

st.caption(
    "Variable contribution excludes night-store fixed costs. "
    "Delivered GMV is before refund adjustments."
)

st.metric(
    "Estimated Night Store Fixed Cost",
    f"₹{night_store_fixed_cost:,.0f}"
)

st.caption(
    "Shared night-store overhead for the selected cities and dates. "
    "It is not allocated to an individual experiment group."
)


# ==========================================================
# 8. DAILY ORDER TREND
# ==========================================================

st.divider()
st.subheader("Daily Delivered Orders")

daily = (
    filtered.groupby("order_date")
    .agg(
        orders=("orders", "sum"),
        gmv=("gmv", "sum"),
        contribution=("variable_contribution", "sum")
    )
    .reset_index()
)

fig_daily = px.line(
    daily,
    x="order_date",
    y="orders",
    markers=True,
    title="Daily Delivered Orders"
)

fig_daily.update_layout(
    xaxis_title="Date",
    yaxis_title="Number of Orders",
    hovermode="x unified"
)

st.plotly_chart(
    fig_daily,
    width="stretch"
)


# ==========================================================
# 9. WEEKLY ORDER TREND
# ==========================================================

st.subheader("Weekly Order Trend")

weekly_data = filtered.copy()

weekly_data["week"] = (
    pd.to_datetime(weekly_data["order_date"])
    .dt.to_period("W")
    .astype(str)
)

weekly = (
    weekly_data.groupby("week")
    .agg(
        orders=("orders", "sum"),
        gmv=("gmv", "sum")
    )
    .reset_index()
)

fig_weekly = px.bar(
    weekly,
    x="week",
    y="orders",
    title="Weekly Delivered Orders"
)

fig_weekly.update_layout(
    xaxis_title="Week",
    yaxis_title="Number of Orders"
)

st.plotly_chart(
    fig_weekly,
    width="stretch"
)


# ==========================================================
# 10. HOURLY DEMAND
# ==========================================================

st.subheader("Hourly Demand Analysis")

hourly = (
    filtered.groupby("hour_ist")
    .agg(
        orders=("orders", "sum"),
        contribution=("variable_contribution", "sum")
    )
    .reset_index()
)

fig_hour = px.bar(
    hourly,
    x="hour_ist",
    y="orders",
    title="Orders by Hour (IST)",
    labels={
        "hour_ist": "Hour of Day",
        "orders": "Number of Orders"
    }
)

fig_hour.update_xaxes(dtick=1)

st.plotly_chart(
    fig_hour,
    width="stretch"
)


# ==========================================================
# 11. CITY PERFORMANCE
# ==========================================================

st.subheader("City Performance")

city_performance = (
    filtered.groupby("city_clean")
    .agg(
        orders=("orders", "sum"),
        gmv=("gmv", "sum"),
        contribution=("variable_contribution", "sum")
    )
    .reset_index()
)

city_performance["contribution_per_order"] = (
    city_performance["contribution"]
    / city_performance["orders"]
)

fig_city = px.bar(
    city_performance,
    x="city_clean",
    y="contribution_per_order",
    title="Variable Contribution per Order by City",
    labels={
        "city_clean": "City",
        "contribution_per_order": "Contribution per Order (₹)"
    }
)

st.plotly_chart(
    fig_city,
    width="stretch"
)


# ==========================================================
# 12. EXPERIMENT GROUP COMPARISON
# ==========================================================

st.subheader("Experiment Group Comparison")

experiment_data = (
    filtered.groupby("experiment_group")
    .agg(
        orders=("orders", "sum"),
        gmv=("gmv", "sum"),
        contribution=("variable_contribution", "sum")
    )
    .reset_index()
)

if not experiment_data.empty:

    experiment_data["contribution_per_order"] = (
        experiment_data["contribution"]
        / experiment_data["orders"]
    )

    st.dataframe(
        experiment_data.round(2),
        width="stretch",
        hide_index=True
    )

else:

    st.info("No experiment-group data is available.")


# ==========================================================
# 13. VERIFIED BUSINESS FINDINGS
# ==========================================================

st.divider()
st.subheader("Key Night-time Business Findings")

st.caption(
    "These are full-period analysis results, not recalculated "
    "when the dashboard filters change."
)

f1, f2, f3 = st.columns(3)

f1.metric(
    "Night Order Share",
    "16.89%"
)

f2.metric(
    "Night Repeat Rate",
    "85.72%"
)

f3.metric(
    "Night Contribution / Order",
    "−₹21.52"
)

st.markdown(
    """
    **Experiment findings — since launch**

    - Free delivery increased night orders per assigned user by **14.85%**.
    - Variable contribution per assigned user decreased by **₹12.48**.
    - The order-frequency lift does not by itself justify a universal
      free-delivery rollout.
    """
)


# ==========================================================
# 14. PUBLIC DATA NOTE
# ==========================================================

st.divider()

st.info(
    "This dashboard uses aggregated business data. "
    "Individual order and customer records are not displayed or downloadable."
)

st.caption(
    "Zippto Night Owl Analytics | "
    "Built with Python, Pandas, Plotly and Streamlit"
)
