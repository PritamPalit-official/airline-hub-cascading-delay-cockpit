"""DuckDB warehouse builder and Turnaround Buffer What-If Cascade Simulator."""

from __future__ import annotations

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

from .config import (
    AFTERNOON_START_HOUR,
    DOT_DELAY_THRESHOLD_MINS,
    SQL_PREP_PATH,
    TURNAROUND_BUFFER_SCENARIOS,
)


def build_airline_warehouse(
    raw_df: pd.DataFrame,
    sql_path: Path = SQL_PREP_PATH,
) -> dict[str, pd.DataFrame]:
    """Load raw flight legs into DuckDB, execute cascade SQL, and return analytical views."""
    con = duckdb.connect(database=":memory:")
    con.register("raw_flight_legs", raw_df)
    sql_script = Path(sql_path).read_text(encoding="utf-8")
    con.execute(sql_script)

    outputs = {
        "fact_flight_legs": con.execute(
            "SELECT * FROM fact_flight_legs ORDER BY flight_date, tail_num, leg_seq"
        ).df(),
        "executive_kpis": con.execute("SELECT * FROM v_executive_network_kpis").df(),
        "hub_geospatial": con.execute("SELECT * FROM v_hub_geospatial_summary").df(),
        "hub_hour_lod": con.execute("SELECT * FROM v_hub_hour_lod_benchmark").df(),
        "leg_sequence": con.execute("SELECT * FROM v_leg_sequence_cascade").df(),
        "carrier_causes": con.execute("SELECT * FROM v_carrier_cause_breakdown").df(),
        "daily_trend": con.execute("SELECT * FROM v_daily_network_trend").df(),
    }
    con.close()
    return outputs


def simulate_turnaround_buffers(
    fact_df: pd.DataFrame,
    buffers_mins: list[int] | None = None,
) -> pd.DataFrame:
    """Simulate +0..+20 min turnaround padding across sequential daily tail chains.

    Propagates delay reduction leg-by-leg along each (tail_num, flight_date) chain:
    absorbing incoming delay at Leg k lowers Leg k's arrival delay, which in turn
    reduces inherited delay on Leg k+1..5 in the afternoon/evening bank.
    """
    if buffers_mins is None:
        buffers_mins = list(TURNAROUND_BUFFER_SCENARIOS)

    # Sort deterministically by tail-day chain so leg_seq 1..max aligns cleanly
    df = fact_df.sort_values(["flight_date", "tail_num", "leg_seq"]).reset_index(drop=True)

    tail_day_codes, _ = pd.factorize(df["flight_date"].astype(str) + "|" + df["tail_num"].astype(str), sort=False)
    leg_seq = df["leg_seq"].to_numpy(dtype=np.int32)
    dep_hour = df["dep_hour"].to_numpy(dtype=np.int32)
    base_dep = df["dep_delay"].to_numpy(dtype=np.float64)
    base_arr = df["arr_delay"].to_numpy(dtype=np.float64)
    base_prev_arr = df["prev_arr_delay"].to_numpy(dtype=np.float64)
    base_inherited = df["inherited_delay_mins"].to_numpy(dtype=np.float64)

    # Signed root component preserves early pushbacks (<0) when inherited == 0
    root_signed = np.where(base_dep >= 0.0, np.maximum(base_dep - base_inherited, 0.0), base_dep)
    enroute_delta = base_arr - base_dep

    # Delay absorbed by baseline turnaround before extra buffer B is added
    base_slack = np.maximum(base_prev_arr - base_inherited, 0.0)
    max_leg = int(leg_seq.max()) if len(leg_seq) else 1

    # Precompute previous row pointer when leg_seq > 1 (guaranteed consecutive after sort)
    same_prev = np.zeros(len(df), dtype=bool)
    same_prev[1:] = tail_day_codes[1:] == tail_day_codes[:-1]

    afternoon_mask = dep_hour >= AFTERNOON_START_HOUR
    base_afternoon_delayed = int((afternoon_mask & (base_dep >= DOT_DELAY_THRESHOLD_MINS)).sum())
    base_afternoon_cascade_flights = int(
        (afternoon_mask & (base_dep >= DOT_DELAY_THRESHOLD_MINS) & (base_inherited > np.maximum(base_dep - base_inherited, 0.0))).sum()
    )
    base_total_inherited_mins = float(base_inherited.sum())
    base_afternoon_inherited_mins = float(base_inherited[afternoon_mask].sum())

    rows: list[dict[str, float | int]] = []
    for buf in sorted(set(int(b) for b in buffers_mins)):
        sim_dep = base_dep.copy()
        sim_arr = base_arr.copy()
        sim_inherited = np.zeros_like(base_inherited)

        # Propagate leg by leg (typically 5 vectorized passes)
        for k in range(1, max_leg + 1):
            mask_k = leg_seq == k
            if not np.any(mask_k):
                continue
            if k == 1:
                sim_inherited[mask_k] = 0.0
                sim_dep[mask_k] = base_dep[mask_k]
                sim_arr[mask_k] = base_arr[mask_k]
            else:
                idx = np.where(mask_k & same_prev)[0]
                sim_prev_arr = sim_arr[idx - 1]
                # Only positive incoming delays beyond (baseline turnaround slack + extra buffer) spill over
                new_inh = np.maximum(0.0, sim_prev_arr - (base_slack[idx] + float(buf)))
                # Never exceed baseline inherited delay when buffer >= 0
                new_inh = np.minimum(new_inh, base_inherited[idx]) if buf >= 0 else new_inh
                sim_inherited[idx] = np.round(new_inh, 1)
                sim_dep[idx] = np.round(root_signed[idx] + sim_inherited[idx], 1)
                sim_arr[idx] = np.round(sim_dep[idx] + enroute_delta[idx], 1)

        all_delayed_mask = sim_dep >= DOT_DELAY_THRESHOLD_MINS
        aft_delayed_mask = afternoon_mask & all_delayed_mask
        aft_cascade_mask = aft_delayed_mask & (sim_inherited > np.maximum(sim_dep - sim_inherited, 0.0))

        aft_delayed_cnt = int(aft_delayed_mask.sum())
        aft_cascade_cnt = int(aft_cascade_mask.sum())
        total_inh_mins = float(sim_inherited.sum())
        aft_inh_mins = float(sim_inherited[afternoon_mask].sum())

        aft_cascades_absorbed_flights = max(0, base_afternoon_cascade_flights - aft_cascade_cnt)
        aft_cascades_absorbed_pct = (
            round(aft_cascades_absorbed_flights * 100.0 / base_afternoon_cascade_flights, 2)
            if base_afternoon_cascade_flights > 0
            else 0.0
        )
        aft_delay_mins_absorbed = max(0.0, base_afternoon_inherited_mins - aft_inh_mins)
        aft_delay_mins_absorbed_pct = (
            round(aft_delay_mins_absorbed * 100.0 / base_afternoon_inherited_mins, 2)
            if base_afternoon_inherited_mins > 0
            else 0.0
        )

        rows.append(
            {
                "buffer_mins": int(buf),
                "total_legs": int(len(df)),
                "network_on_time_dep_pct": round((1.0 - float(all_delayed_mask.mean())) * 100.0, 2),
                "network_dep_delay_15_pct": round(float(all_delayed_mask.mean()) * 100.0, 2),
                "network_avg_dep_delay_mins": round(float(sim_dep.mean()), 2),
                "afternoon_legs": int(afternoon_mask.sum()),
                "afternoon_delayed_flights": aft_delayed_cnt,
                "afternoon_dep_delay_15_pct": round(float(aft_delayed_cnt * 100.0 / afternoon_mask.sum()), 2),
                "afternoon_avg_dep_delay_mins": round(float(sim_dep[afternoon_mask].mean()), 2),
                "afternoon_cascade_flights": aft_cascade_cnt,
                "afternoon_cascades_absorbed_flights": aft_cascades_absorbed_flights,
                "afternoon_cascades_absorbed_pct": aft_cascades_absorbed_pct,
                "afternoon_inherited_delay_mins": round(aft_inh_mins, 1),
                "afternoon_inherited_mins_absorbed": round(aft_delay_mins_absorbed, 1),
                "afternoon_inherited_mins_absorbed_pct": aft_delay_mins_absorbed_pct,
                "total_inherited_delay_mins": round(total_inh_mins, 1),
                "total_inherited_mins_absorbed": round(max(0.0, base_total_inherited_mins - total_inh_mins), 1),
            }
        )

    return pd.DataFrame(rows)
