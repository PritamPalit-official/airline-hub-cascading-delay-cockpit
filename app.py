"""Streamlit Interactive Cockpit: Airline On-Time Performance & Cascading Hub-Delay."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from airkit.config import CLEAN_CSV_PATH, SQL_PREP_PATH
from airkit.engine import build_airline_warehouse, simulate_turnaround_buffers
from airkit.simulate import load_raw_flight_legs

st.set_page_config(
    page_title="Airline Hub & Cascading Delay Cockpit",
    page_icon="✈️",
    layout="wide",
)


@st.cache_data(show_spinner="Building DuckDB tail-chain cascade warehouse...")
def load_cockpit_data() -> pd.DataFrame:
    if CLEAN_CSV_PATH.exists():
        return pd.read_csv(CLEAN_CSV_PATH)
    raw_df = load_raw_flight_legs()
    warehouse = build_airline_warehouse(raw_df)
    return warehouse["fact_flight_legs"]


fact_df = load_cockpit_data()

st.title("✈️ Airline On-Time Performance & Cascading Hub-Delay Cockpit")
st.caption(
    "DuckDB `LAG(arr_delay)` tail-chain decomposition, `{FIXED [Origin_Airport], [Dep_Hour]}` benchmarks, "
    "5 BTS delay causes, and interactive Turnaround Buffer What-If simulation."
)

# Sidebar Filters & What-If Control
st.sidebar.header("Flight Network Filters")
all_hubs = sorted(fact_df["origin_airport"].unique().tolist())
selected_hubs = st.sidebar.multiselect("Origin Hubs", all_hubs, default=all_hubs)

all_carriers = sorted(fact_df["carrier_code"].unique().tolist())
selected_carriers = st.sidebar.multiselect("Carriers", all_carriers, default=all_carriers)

hour_range = st.sidebar.slider("Departure Hour Range", min_value=5, max_value=23, value=(5, 23))
all_legs = sorted(fact_df["leg_seq"].unique().tolist())
selected_legs = st.sidebar.multiselect("Daily Leg Sequence", all_legs, default=all_legs)

st.sidebar.markdown("---")
st.sidebar.header("Turnaround Buffer What-If")
selected_buffer = st.sidebar.select_slider(
    "Added Ground Turnaround Buffer (mins)",
    options=[0, 5, 10, 15, 20],
    value=10,
)

filtered = fact_df[
    fact_df["origin_airport"].isin(selected_hubs)
    & fact_df["carrier_code"].isin(selected_carriers)
    & fact_df["dep_hour"].between(hour_range[0], hour_range[1])
    & fact_df["leg_seq"].isin(selected_legs)
].copy()

if filtered.empty:
    st.warning("No flight legs match the current filter selection. Broaden your sidebar filters.")
    st.stop()

# Compute simulation across filtered slice (using full tail chains for chosen carriers/hubs when possible)
sim_source = fact_df[fact_df["carrier_code"].isin(selected_carriers)].copy()
sim_df = simulate_turnaround_buffers(sim_source, buffers_mins=[0, 5, 10, 15, 20])
sel_sim = sim_df[sim_df["buffer_mins"] == selected_buffer].iloc[0]

# Top KPI Ribbon
pos_dep_sum = float(np.maximum(filtered["dep_delay"], 0.0).sum())
inh_sum = float(filtered["inherited_delay_mins"].sum())
inh_share = (inh_sum * 100.0 / pos_dep_sum) if pos_dep_sum > 0 else 0.0
otp_pct = (1.0 - float(filtered["dep_delay_15_flag"].mean())) * 100.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Flight Legs (Filtered)", f"{len(filtered):,}")
k2.metric("On-Time Departure (<15m)", f"{otp_pct:.1f}%")
k3.metric("Mean Departure Delay", f"{filtered['dep_delay'].mean():.1f}m")
k4.metric("Inherited Cascade Share", f"{inh_share:.1f}%")
k5.metric(
    f"Afternoon Cascades Absorbed (+{selected_buffer}m)",
    f"{sel_sim['afternoon_cascades_absorbed_pct']:.1f}%",
    delta=f"-{int(sel_sim['afternoon_cascades_absorbed_flights']):,} delayed legs",
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Tail-Chain Cascades",
        "2. Hub-Hour LOD & US Map",
        "3. BTS Causes & Carriers",
        "4. Turnaround Buffer Simulator & SQL",
    ]
)

with tab1:
    c1, c2 = st.columns(2)
    leg_agg = (
        filtered.groupby("leg_seq", as_index=False)
        .agg(
            legs=("flight_id", "count"),
            dep_delay_15_pct=("dep_delay_15_flag", lambda s: s.mean() * 100.0),
            avg_root=("root_cause_origin_mins", "mean"),
            avg_inh=("inherited_delay_mins", "mean"),
        )
        .sort_values("leg_seq")
    )
    with c1:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=140)
        x = np.arange(len(leg_agg))
        ax.bar(x, leg_agg["avg_root"], color="#1d4ed8", label="Root-Cause Origin (mins)")
        ax.bar(x, leg_agg["avg_inh"], bottom=leg_agg["avg_root"], color="#dc2626", label="Inherited Turnaround (mins)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Leg {int(l)}" for l in leg_agg["leg_seq"]])
        ax.set_title("Mean Departure Delay by Daily Leg Sequence", fontweight="bold")
        ax.set_ylabel("Delay (mins)")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        hr_agg = (
            filtered.groupby("dep_hour", as_index=False)
            .agg(avg_root=("root_cause_origin_mins", "mean"), avg_inh=("inherited_delay_mins", "mean"))
            .sort_values("dep_hour")
        )
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=140)
        ax.plot(hr_agg["dep_hour"], hr_agg["avg_root"], marker="o", color="#1d4ed8", label="Root-Cause Origin")
        ax.plot(hr_agg["dep_hour"], hr_agg["avg_inh"], marker="s", color="#dc2626", label="Inherited Turnaround")
        ax.axvspan(14, 22, color="#fef2f2", alpha=0.8)
        ax.set_title("Hourly Cascade Wave (05:00 – 23:00)", fontweight="bold")
        ax.set_xlabel("Departure Hour")
        ax.set_ylabel("Mean Delay (mins)")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.dataframe(leg_agg.round(2), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Origin Hub × Departure Hour Benchmark (`{FIXED [Origin_Airport], [Dep_Hour] : AVG([Dep_Delay])}`)")
    pivot = (
        filtered.groupby(["origin_airport", "dep_hour"], as_index=False)["dep_delay"]
        .mean()
        .pivot(index="origin_airport", columns="dep_hour", values="dep_delay")
    )
    fig, ax = plt.subplots(figsize=(13.5, 4.8), dpi=140)
    sns.heatmap(pivot, cmap="YlOrRd", annot=True, fmt=".0f", annot_kws={"size": 7.5}, ax=ax)
    ax.set_title("Hub-Hour Mean Departure Delay (mins)", fontweight="bold")
    ax.set_xlabel("Departure Hour")
    ax.set_ylabel("Origin Hub")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    hub_geo = (
        filtered.groupby(["origin_airport", "origin_city", "origin_state", "origin_lat", "origin_lon", "hub_tier"], as_index=False)
        .agg(
            departures=("flight_id", "count"),
            on_time_dep_pct=("dep_delay_15_flag", lambda s: (1.0 - s.mean()) * 100.0),
            avg_dep_delay_mins=("dep_delay", "mean"),
            avg_root_cause_mins=("root_cause_origin_mins", "mean"),
            avg_inherited_delay_mins=("inherited_delay_mins", "mean"),
        )
        .sort_values("avg_dep_delay_mins", ascending=False)
    )
    st.dataframe(hub_geo.round(2), use_container_width=True, hide_index=True)

with tab3:
    carrier_agg = (
        filtered.groupby(["carrier_code", "carrier_name"], as_index=False)
        .agg(
            legs=("flight_id", "count"),
            on_time_dep_pct=("dep_delay_15_flag", lambda s: (1.0 - s.mean()) * 100.0),
            avg_dep_delay_mins=("dep_delay", "mean"),
            carrier_delay=("carrier_delay", "mean"),
            weather_delay=("weather_delay", "mean"),
            nas_delay=("nas_delay", "mean"),
            security_delay=("security_delay", "mean"),
            late_aircraft_delay=("late_aircraft_delay", "mean"),
        )
        .sort_values("avg_dep_delay_mins", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(11.5, 4.2), dpi=140)
    y = np.arange(len(carrier_agg))
    left = np.zeros(len(carrier_agg))
    for col, label, color in [
        ("late_aircraft_delay", "Late Aircraft (Cascade)", "#dc2626"),
        ("carrier_delay", "Carrier", "#2563eb"),
        ("nas_delay", "NAS / ATC", "#f59e0b"),
        ("weather_delay", "Weather", "#0d9488"),
        ("security_delay", "Security", "#64748b"),
    ]:
        vals = carrier_agg[col].to_numpy()
        ax.barh(y, vals, left=left, label=label, color=color, height=0.56)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(carrier_agg["carrier_code"] + " - " + carrier_agg["carrier_name"])
    ax.set_title("5 Standard BTS Delay Causes by Carrier (Mean mins/flight)", fontweight="bold")
    ax.set_xlabel("Mean Attributed Delay (mins)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(carrier_agg.round(2), use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Turnaround Buffer What-If Simulation (+0 to +20 mins)")
    st.dataframe(sim_df, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=140)
    ax.plot(
        sim_df["buffer_mins"],
        sim_df["afternoon_cascades_absorbed_pct"],
        marker="o",
        linewidth=2.4,
        color="#047857",
        label="Afternoon Cascade Flights Absorbed (%)",
    )
    ax.plot(
        sim_df["buffer_mins"],
        sim_df["afternoon_inherited_mins_absorbed_pct"],
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color="#1d4ed8",
        label="Afternoon Inherited Minutes Absorbed (%)",
    )
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_title("Cascading Afternoon Delays Absorbed vs Added Turnaround Buffer", fontweight="bold")
    ax.set_xlabel("Added Turnaround Buffer (mins)")
    ax.set_ylabel("Reduction vs Baseline (%)")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("View DuckDB Cascade Decomposition SQL (`sql/prep_airline_cascades.sql`)"):
        st.code(Path(SQL_PREP_PATH).read_text(encoding="utf-8"), language="sql")
