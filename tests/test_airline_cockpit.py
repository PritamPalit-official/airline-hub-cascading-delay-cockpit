"""Unit tests for Airline On-Time Performance & Cascading Hub-Delay Cockpit."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from airkit.config import AIRPORTS, CARRIERS, TURNAROUND_BUFFER_SCENARIOS
from airkit.engine import build_airline_warehouse, simulate_turnaround_buffers
from airkit.simulate import load_raw_flight_legs, simulate_flight_legs


@pytest.fixture(scope="module")
def simulated_warehouse() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    raw_df = simulate_flight_legs(n_legs=80_000, seed=42)
    warehouse = build_airline_warehouse(raw_df)
    return raw_df, warehouse


def test_simulation_scale_determinism_and_schema(simulated_warehouse) -> None:
    raw_df, _ = simulated_warehouse
    assert len(raw_df) == 80_000
    assert raw_df["carrier_code"].nunique() == 6
    assert set(raw_df["carrier_code"].unique()) == set(CARRIERS.keys())
    assert set(["ATL", "ORD", "DFW", "DEN", "LAX", "JFK", "SFO", "SEA"]).issubset(
        set(raw_df["origin_airport"].unique())
    )

    # Verify valid US coordinates for Tableau geospatial mapping
    assert raw_df["origin_lat"].between(24.0, 50.0).all()
    assert raw_df["origin_lon"].between(-125.0, -66.0).all()

    # Verify all 5 BTS delay cause columns are non-negative
    for col in ["carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"]:
        assert (raw_df[col] >= 0.0).all()

    # Determinism check with smaller slice
    s1 = simulate_flight_legs(n_legs=1_500, seed=42)
    s2 = simulate_flight_legs(n_legs=1_500, seed=42)
    pd.testing.assert_frame_equal(s1, s2)


def test_tail_chain_lag_decomposition_invariants(simulated_warehouse) -> None:
    _, warehouse = simulated_warehouse
    fact = warehouse["fact_flight_legs"]
    leg_seq_df = warehouse["leg_sequence"]

    # Every daily tail rotation has 1..5 sequential legs
    assert fact["leg_seq"].min() == 1
    assert fact["leg_seq"].max() <= 5

    # Leg 1 must always have zero inherited turnaround delay and prev_arr_delay == 0
    leg1 = fact[fact["leg_seq"] == 1]
    assert (leg1["prev_arr_delay"] == 0.0).all()
    assert (leg1["inherited_delay_mins"] == 0.0).all()

    # Decomposition identity: inherited + root_cause == max(dep_delay, 0)
    pos_dep = np.maximum(fact["dep_delay"].to_numpy(), 0.0)
    reconstructed = (fact["inherited_delay_mins"] + fact["root_cause_origin_mins"]).to_numpy()
    assert np.allclose(reconstructed, pos_dep, atol=0.11)

    # Cascading amplification: Leg 4/5 inherited delay share must exceed Leg 2
    share_by_leg = dict(zip(leg_seq_df["leg_seq"], leg_seq_df["inherited_delay_share_pct"]))
    assert share_by_leg[1] == 0.0
    assert share_by_leg[4] > share_by_leg[2]
    assert share_by_leg[5] > share_by_leg[2]


def test_hub_hour_fixed_lod_matches_direct_groupby(simulated_warehouse) -> None:
    _, warehouse = simulated_warehouse
    fact = warehouse["fact_flight_legs"]
    lod_df = warehouse["hub_hour_lod"]

    direct = (
        fact.groupby(["origin_airport", "dep_hour"], as_index=False)["dep_delay"]
        .mean()
        .rename(columns={"dep_delay": "expected_avg"})
    )
    merged = lod_df.merge(direct, on=["origin_airport", "dep_hour"], how="inner")
    assert len(merged) == len(lod_df)
    assert np.allclose(merged["hub_hour_avg_dep_delay"], merged["expected_avg"].round(2), atol=0.02)


def test_turnaround_buffer_what_if_monotonic_absorption(simulated_warehouse) -> None:
    _, warehouse = simulated_warehouse
    fact = warehouse["fact_flight_legs"]
    sim_df = simulate_turnaround_buffers(fact, buffers_mins=TURNAROUND_BUFFER_SCENARIOS)

    assert list(sim_df["buffer_mins"]) == [0, 5, 10, 15, 20]

    # Baseline (+0m) must match exact network OTP and 0 absorbed cascades
    base_row = sim_df.iloc[0]
    expected_otp = round((1.0 - float(fact["dep_delay_15_flag"].mean())) * 100.0, 2)
    assert base_row["network_on_time_dep_pct"] == pytest.approx(expected_otp, abs=0.02)
    assert base_row["afternoon_cascades_absorbed_flights"] == 0
    assert base_row["afternoon_cascades_absorbed_pct"] == 0.0

    # Larger turnaround buffers monotonically absorb more afternoon cascade flights and delay minutes
    absorbed_flights = sim_df["afternoon_cascades_absorbed_flights"].to_numpy()
    absorbed_mins = sim_df["afternoon_inherited_mins_absorbed"].to_numpy()
    aft_delay_pct = sim_df["afternoon_dep_delay_15_pct"].to_numpy()
    assert np.all(np.diff(absorbed_flights) >= 0)
    assert np.all(np.diff(absorbed_mins) >= 0)
    assert np.all(np.diff(aft_delay_pct) <= 0)
    assert absorbed_flights[-1] > 0


def test_auto_loader_reads_external_raw_csv(tmp_path: Path) -> None:
    sample_csv = tmp_path / "bts_sample.csv"
    pd.DataFrame(
        [
            {
                "FL_DATE": "2025-03-10",
                "OP_UNIQUE_CARRIER": "DL",
                "TAIL_NUM": "N901DL",
                "ORIGIN": "ATL",
                "DEST": "ORD",
                "CRS_DEP_TIME": 715,
                "CRS_ARR_TIME": 845,
                "DEP_DELAY": 25.0,
                "ARR_DELAY": 30.0,
                "CARRIER_DELAY": 25.0,
                "WEATHER_DELAY": 0.0,
                "NAS_DELAY": 5.0,
                "SECURITY_DELAY": 0.0,
                "LATE_AIRCRAFT_DELAY": 0.0,
            },
            {
                "FL_DATE": "2025-03-10",
                "OP_UNIQUE_CARRIER": "DL",
                "TAIL_NUM": "N901DL",
                "ORIGIN": "ORD",
                "DEST": "JFK",
                "CRS_DEP_TIME": 935,
                "CRS_ARR_TIME": 1245,
                "DEP_DELAY": 22.0,
                "ARR_DELAY": 20.0,
                "CARRIER_DELAY": 2.0,
                "WEATHER_DELAY": 0.0,
                "NAS_DELAY": 0.0,
                "SECURITY_DELAY": 0.0,
                "LATE_AIRCRAFT_DELAY": 20.0,
            },
        ]
    ).to_csv(sample_csv, index=False)

    loaded = load_raw_flight_legs(raw_dir=tmp_path)
    assert len(loaded) == 2
    assert loaded.loc[0, "origin_lat"] == pytest.approx(float(AIRPORTS["ATL"]["lat"]), abs=1e-4)
    wh = build_airline_warehouse(loaded)
    fact = wh["fact_flight_legs"]
    assert fact.loc[1, "prev_arr_delay"] == 30.0
    assert fact.loc[1, "inherited_delay_mins"] == 20.0
    assert fact.loc[1, "root_cause_origin_mins"] == 2.0
