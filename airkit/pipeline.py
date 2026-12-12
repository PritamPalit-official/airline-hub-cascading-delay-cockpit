"""End-to-end Airline On-Time Performance & Cascading Hub-Delay Cockpit pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import (
    ASSETS_DIR,
    CLEAN_CSV_PATH,
    DEFAULT_SEED,
    EXPORT_DIR,
    IMAGES_DIR,
    SNAPSHOT_JSON,
    TARGET_LEGS,
)
from .engine import build_airline_warehouse, simulate_turnaround_buffers
from .simulate import load_raw_flight_legs


def _plot_cascade_by_leg_and_hour(
    leg_df: pd.DataFrame,
    fact_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot Root-Cause vs Inherited Delay decomposition across Leg 1..5 and Departure Hour."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=180)

    # Panel A: Leg Sequence Stacked Bar (Root-Cause Origin vs Inherited Turnaround)
    x = np.arange(len(leg_df))
    labels = [f"Leg {int(s)}" for s in leg_df["leg_seq"]]
    root_vals = leg_df["avg_root_cause_mins"].to_numpy()
    inh_vals = leg_df["avg_inherited_delay_mins"].to_numpy()
    shares = leg_df["inherited_delay_share_pct"].to_numpy()

    axes[0].bar(x, root_vals, width=0.58, color="#1d4ed8", label="Root-Cause Origin Delay (mins)")
    axes[0].bar(x, inh_vals, width=0.58, bottom=root_vals, color="#dc2626", label="Inherited Turnaround Delay (mins)")

    totals = root_vals + inh_vals
    for i, (tot, inh, sh) in enumerate(zip(totals, inh_vals, shares)):
        axes[0].text(
            i,
            tot + 0.35,
            f"{tot:.1f}m\n({sh:.0f}% inh.)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
        )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9.5)
    axes[0].set_ylim(0, max(totals.max() * 1.28, 12.0))
    axes[0].set_title("Tail-Chain Delay Decomposition by Daily Leg Sequence", fontweight="bold", pad=12)
    axes[0].set_xlabel("Sequential Daily Aircraft Leg (Tail Rotation)")
    axes[0].set_ylabel("Mean Positive Departure Delay (mins)")
    axes[0].legend(loc="upper left", frameon=True, fontsize=8.8)

    # Panel B: Hourly Root vs Inherited Delay Wave
    hourly = (
        fact_df.groupby("dep_hour", as_index=False)
        .agg(
            avg_root=("root_cause_origin_mins", "mean"),
            avg_inh=("inherited_delay_mins", "mean"),
            delay_rate=("dep_delay_15_flag", "mean"),
        )
        .sort_values("dep_hour")
    )
    hourly["delay_rate_pct"] = hourly["delay_rate"] * 100.0

    axes[1].axvspan(14, 22, color="#fef2f2", alpha=0.85, label="Afternoon/Evening Cascade Window (14–22h)")
    axes[1].plot(
        hourly["dep_hour"],
        hourly["avg_root"],
        marker="o",
        linewidth=2.2,
        color="#1d4ed8",
        label="Root-Cause Origin Delay (mins)",
    )
    axes[1].plot(
        hourly["dep_hour"],
        hourly["avg_inh"],
        marker="s",
        linewidth=2.4,
        color="#dc2626",
        label="Inherited Turnaround Delay (mins)",
    )
    axes[1].set_title("Diurnal Propagation: Morning Root Delays Compound by Afternoon", fontweight="bold", pad=12)
    axes[1].set_xlabel("Scheduled Departure Hour (Local 05:00 – 23:00)")
    axes[1].set_ylabel("Mean Delay Component (mins)")
    axes[1].set_xticks(range(int(hourly["dep_hour"].min()), int(hourly["dep_hour"].max()) + 1, 2))
    axes[1].set_ylim(0, max(hourly["avg_inh"].max(), hourly["avg_root"].max()) * 1.28)
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.5)

    plt.tight_layout(pad=1.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_hub_hour_lod_heatmap(hub_hour_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Origin Airport x Departure Hour matrix replicating Tableau FIXED LOD benchmark."""
    sns.set_theme(style="white")

    # Keep statistically populated hub-hour cells (>= 15 departures) so sparse tail hours don't distort scale
    dense_df = hub_hour_df[hub_hour_df["departures"] >= 15].copy()
    if dense_df.empty:
        dense_df = hub_hour_df.copy()

    # Sort hubs by overall average departure delay descending
    hub_order = (
        dense_df[["origin_airport", "hub_overall_avg_dep_delay"]]
        .drop_duplicates()
        .sort_values("hub_overall_avg_dep_delay", ascending=False)["origin_airport"]
        .tolist()
    )
    pivot = (
        dense_df.pivot(index="origin_airport", columns="dep_hour", values="hub_hour_avg_dep_delay")
        .reindex(hub_order)
    )
    pivot = pivot.loc[:, sorted(pivot.columns)]

    fig, ax = plt.subplots(figsize=(14.6, 5.8), dpi=180)
    sns.heatmap(
        pivot,
        cmap="YlOrRd",
        annot=True,
        fmt=".0f",
        annot_kws={"size": 8.0},
        linewidths=0.4,
        linecolor="#f8fafc",
        cbar_kws={"label": "Mean Departure Delay (mins)"},
        ax=ax,
    )

    # Highlight afternoon/evening hub wave (columns corresponding to hours 14..max_hour)
    cols = list(pivot.columns)
    if 14 in cols:
        c_start = cols.index(14)
        c_end = len(cols)
        last_hr = cols[-1]
        ax.axvspan(c_start, c_end, facecolor="none", edgecolor="#111827", linewidth=2.2, linestyle="--")
        ax.text(
            (c_start + c_end) / 2.0,
            -0.35,
            f"Peak Afternoon/Evening Hub Congestion (14:00–{last_hr:02d}:00)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
            color="#111827",
        )

    ax.set_title(
        "Hub-Hour Benchmark Matrix: {FIXED [Origin_Airport], [Dep_Hour] : AVG([Dep_Delay])}",
        fontweight="bold",
        fontsize=12.5,
        pad=28,
    )
    ax.set_xlabel("Scheduled Departure Hour")
    ax.set_ylabel("Origin Hub (Sorted by Overall Mean Delay)")
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_turnaround_buffer_simulator(sim_df: pd.DataFrame, out_path: Path) -> None:
    """Plot +0..+20 min Turnaround Buffer What-If impact on afternoon cascading delays."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=180)

    x = np.arange(len(sim_df))
    labels = [f"+{int(b)}m\nBuffer" if b > 0 else "Baseline\n(+0m)" for b in sim_df["buffer_mins"]]

    # Panel A: Afternoon 15+ min Delay Rate & Avg Delay
    bar_colors = ["#64748b", "#3b82f6", "#0284c7", "#0f766e", "#047857"]
    bars = axes[0].bar(x, sim_df["afternoon_dep_delay_15_pct"], width=0.56, color=bar_colors, alpha=0.9)
    for idx, row in sim_df.iterrows():
        axes[0].text(
            idx,
            row["afternoon_dep_delay_15_pct"] + 0.6,
            f"{row['afternoon_dep_delay_15_pct']:.1f}%\n({row['afternoon_avg_dep_delay_mins']:.1f}m)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9.2)
    axes[0].set_ylim(0, sim_df["afternoon_dep_delay_15_pct"].max() * 1.24)
    axes[0].set_title("Afternoon Bank (14:00+) Departure Delay Rate by Buffer", fontweight="bold", pad=12)
    axes[0].set_xlabel("Added Ground Turnaround Buffer")
    axes[0].set_ylabel("Afternoon Flights Delayed >=15m (%)")

    # Panel B: Cascading Afternoon Delays Absorbed (% Flights & % Inherited Delay Minutes)
    axes[1].plot(
        x,
        sim_df["afternoon_cascades_absorbed_pct"],
        marker="o",
        linewidth=2.5,
        color="#047857",
        label="Afternoon Cascade Flights Absorbed (%)",
    )
    axes[1].plot(
        x,
        sim_df["afternoon_inherited_mins_absorbed_pct"],
        marker="s",
        linestyle="--",
        linewidth=2.2,
        color="#1d4ed8",
        label="Afternoon Inherited Minutes Absorbed (%)",
    )

    for idx, row in sim_df.iterrows():
        if row["buffer_mins"] > 0:
            axes[1].annotate(
                f"{row['afternoon_cascades_absorbed_pct']:.1f}%\n({int(row['afternoon_cascades_absorbed_flights']):,} flts)",
                (idx, row["afternoon_cascades_absorbed_pct"]),
                textcoords="offset points",
                xytext=(0, 13),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color="#065f46",
            )
            axes[1].annotate(
                f"{row['afternoon_inherited_mins_absorbed_pct']:.1f}%",
                (idx, row["afternoon_inherited_mins_absorbed_pct"]),
                textcoords="offset points",
                xytext=(0, -19),
                ha="center",
                fontsize=8.0,
                color="#1e40af",
            )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9.2)
    axes[1].set_ylim(-5, 105)
    axes[1].set_title("Turnaround Buffer What-If: Cascading Afternoon Delays Absorbed", fontweight="bold", pad=12)
    axes[1].set_xlabel("Added Ground Turnaround Buffer")
    axes[1].set_ylabel("Reduction vs Baseline (%)")
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.8)

    plt.tight_layout(pad=1.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_carrier_bts_and_hub_map(
    carrier_df: pd.DataFrame,
    hub_geo_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot 5 standard BTS delay causes by carrier and US Hub geospatial delay bubble map."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.5), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.2]})

    # Panel A: Stacked Horizontal Bar of 5 Standard BTS Delay Causes by Carrier
    cdf = carrier_df.sort_values("avg_dep_delay_mins", ascending=True).reset_index(drop=True)
    y = np.arange(len(cdf))
    causes = [
        ("avg_late_aircraft_delay_mins", "Late Aircraft (Cascade)", "#dc2626"),
        ("avg_carrier_delay_mins", "Carrier Delay", "#2563eb"),
        ("avg_nas_delay_mins", "NAS / ATC Congestion", "#f59e0b"),
        ("avg_weather_delay_mins", "Weather Delay", "#0d9488"),
        ("avg_security_delay_mins", "Security Delay", "#64748b"),
    ]
    left = np.zeros(len(cdf))
    for col, label, color in causes:
        vals = cdf[col].to_numpy()
        axes[0].barh(y, vals, left=left, height=0.58, color=color, label=label)
        left += vals

    for i, tot in enumerate(left):
        otp = cdf.loc[i, "on_time_dep_pct"]
        axes[0].text(tot + 0.25, i, f"{tot:.1f}m | OTP {otp:.1f}%", va="center", ha="left", fontsize=8.3, fontweight="bold")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r['carrier_code']} ({r['carrier_name'].split()[0]})" for _, r in cdf.iterrows()], fontsize=9.2)
    axes[0].set_xlim(0, left.max() * 1.36)
    axes[0].set_title("Carrier Benchmark: 5 Standard BTS Delay Causes", fontweight="bold", pad=12)
    axes[0].set_xlabel("Mean Attributed Delay per Flight (mins)")
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.0)

    # Panel B: US Hub Geospatial Bubble Plot (Lon vs Lat) with custom non-overlapping offsets
    sc = axes[1].scatter(
        hub_geo_df["origin_lon"],
        hub_geo_df["origin_lat"],
        s=hub_geo_df["departures"] * 0.045,
        c=hub_geo_df["avg_dep_delay_mins"],
        cmap="YlOrRd",
        edgecolors="#111827",
        linewidth=1.1,
        alpha=0.88,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=axes[1], shrink=0.85, pad=0.02)
    cbar.set_label("Mean Departure Delay (mins)", fontsize=9.0)

    # Careful per-airport label offsets (dx, dy in points) so zero labels overlap
    label_offsets = {
        "ATL": (10, -14),
        "CLT": (10, 8),
        "MCO": (10, -10),
        "JFK": (-14, 12),
        "ORD": (-14, 12),
        "DFW": (-12, -16),
        "DEN": (12, 10),
        "PHX": (10, -14),
        "LAS": (12, 12),
        "LAX": (-10, -18),
        "SFO": (-10, 14),
        "SEA": (12, -6),
    }
    for _, row in hub_geo_df.iterrows():
        code = str(row["origin_airport"])
        dx, dy = label_offsets.get(code, (8, 8))
        axes[1].annotate(
            f"{code} ({row['avg_dep_delay_mins']:.1f}m)",
            (row["origin_lon"], row["origin_lat"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center" if dx == 0 else ("left" if dx > 0 else "right"),
            fontsize=8.2,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd5e1", alpha=0.88),
            zorder=4,
        )

    axes[1].set_xlim(-131, -67)
    axes[1].set_ylim(25, 51)
    axes[1].set_title("US Hub Geospatial Delay & Volume Footprint (Tableau Map Preview)", fontweight="bold", pad=12)
    axes[1].set_xlabel("Longitude (°W)")
    axes[1].set_ylabel("Latitude (°N)")
    axes[1].grid(True, linestyle=":", alpha=0.55)

    plt.tight_layout(pad=1.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(
    n_legs: int = TARGET_LEGS,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Execute full data prep, DuckDB cascade SQL, buffer simulation, exports, and charts."""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_flight_legs(n_legs=n_legs, seed=seed)
    warehouse = build_airline_warehouse(raw_df)
    fact_df = warehouse["fact_flight_legs"]
    buffer_sim_df = simulate_turnaround_buffers(fact_df)

    # Export Tableau-ready CSVs
    fact_df.to_csv(CLEAN_CSV_PATH, index=False)
    warehouse["hub_geospatial"].to_csv(EXPORT_DIR / "hub_geospatial_summary.csv", index=False)
    warehouse["hub_hour_lod"].to_csv(EXPORT_DIR / "hub_hour_lod_benchmark.csv", index=False)
    warehouse["leg_sequence"].to_csv(EXPORT_DIR / "leg_sequence_cascade.csv", index=False)
    warehouse["carrier_causes"].to_csv(EXPORT_DIR / "carrier_cause_breakdown.csv", index=False)
    warehouse["daily_trend"].to_csv(EXPORT_DIR / "daily_network_trend.csv", index=False)
    buffer_sim_df.to_csv(EXPORT_DIR / "turnaround_buffer_what_if.csv", index=False)

    # Generate 4 PNG visualizations
    _plot_cascade_by_leg_and_hour(
        warehouse["leg_sequence"],
        fact_df,
        IMAGES_DIR / "01_cascade_decomposition_by_leg.png",
    )
    _plot_hub_hour_lod_heatmap(
        warehouse["hub_hour_lod"],
        IMAGES_DIR / "02_hub_hour_lod_heatmap.png",
    )
    _plot_turnaround_buffer_simulator(
        buffer_sim_df,
        IMAGES_DIR / "03_turnaround_buffer_simulator.png",
    )
    _plot_carrier_bts_and_hub_map(
        warehouse["carrier_causes"],
        warehouse["hub_geospatial"],
        IMAGES_DIR / "04_carrier_bts_causes_and_hub_map.png",
    )

    # Build exact readout snapshot JSON
    pos_dep_total = float(np.maximum(fact_df["dep_delay"], 0.0).sum())
    inh_total = float(fact_df["inherited_delay_mins"].sum())
    root_total = float(fact_df["root_cause_origin_mins"].sum())
    afternoon_df = fact_df[fact_df["afternoon_bank_flag"] == 1]

    populated_hub_hours = warehouse["hub_hour_lod"][warehouse["hub_hour_lod"]["departures"] >= 15]
    if populated_hub_hours.empty:
        populated_hub_hours = warehouse["hub_hour_lod"]
    peak_hub_hour_row = (
        populated_hub_hours
        .sort_values("hub_hour_avg_dep_delay", ascending=False)
        .iloc[0]
        .to_dict()
    )

    snapshot: dict[str, object] = {
        "network": {
            "total_flight_legs": int(len(fact_df)),
            "unique_tails": int(fact_df["tail_num"].nunique()),
            "unique_airports": int(fact_df["origin_airport"].nunique()),
            "unique_carriers": int(fact_df["carrier_code"].nunique()),
            "date_start": str(fact_df["flight_date"].min()),
            "date_end": str(fact_df["flight_date"].max()),
            "on_time_dep_pct": round((1.0 - float(fact_df["dep_delay_15_flag"].mean())) * 100.0, 2),
            "dep_delay_15_pct": round(float(fact_df["dep_delay_15_flag"].mean()) * 100.0, 2),
            "arr_delay_15_pct": round(float(fact_df["arr_delay_15_flag"].mean()) * 100.0, 2),
            "avg_dep_delay_mins": round(float(fact_df["dep_delay"].mean()), 2),
            "avg_arr_delay_mins": round(float(fact_df["arr_delay"].mean()), 2),
            "avg_root_cause_mins": round(float(fact_df["root_cause_origin_mins"].mean()), 2),
            "avg_inherited_delay_mins": round(float(fact_df["inherited_delay_mins"].mean()), 2),
            "inherited_delay_share_pct": round(inh_total * 100.0 / pos_dep_total, 2) if pos_dep_total > 0 else 0.0,
            "root_cause_share_pct": round(root_total * 100.0 / pos_dep_total, 2) if pos_dep_total > 0 else 0.0,
            "afternoon_flight_legs": int(len(afternoon_df)),
            "afternoon_dep_delay_15_pct": round(float(afternoon_df["dep_delay_15_flag"].mean()) * 100.0, 2),
            "afternoon_avg_dep_delay_mins": round(float(afternoon_df["dep_delay"].mean()), 2),
            "afternoon_inherited_share_pct": round(
                float(afternoon_df["inherited_delay_mins"].sum())
                * 100.0
                / float(np.maximum(afternoon_df["dep_delay"], 0.0).sum()),
                2,
            ),
        },
        "peak_hub_hour": peak_hub_hour_row,
        "leg_sequence": warehouse["leg_sequence"].to_dict(orient="records"),
        "hub_geospatial": warehouse["hub_geospatial"].to_dict(orient="records"),
        "carrier_causes": warehouse["carrier_causes"].to_dict(orient="records"),
        "turnaround_buffer_what_if": buffer_sim_df.to_dict(orient="records"),
    }

    SNAPSHOT_JSON.write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")
    return snapshot


if __name__ == "__main__":
    snap = run_pipeline()
    print(json.dumps(snap["network"], indent=2))
