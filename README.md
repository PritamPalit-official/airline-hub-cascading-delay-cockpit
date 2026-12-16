# Airline On-Time Performance & Cascading Hub-Delay Cockpit

**Live Streamlit App:** [https://pritampalit-official-airline-hub-cascading-delay-coc-app-xpkjk8.streamlit.app/](https://pritampalit-official-airline-hub-cascading-delay-coc-app-xpkjk8.streamlit.app/)

An end-to-end **SQL (DuckDB) + Python + Tableau Public + Streamlit** aviation operations cockpit that decomposes flight delays into **Root-Cause Origin Delays** vs **Inherited Turnaround Cascades** across sequential daily aircraft tail rotations (`tail_num`), benchmarks **Hub × Departure Hour** congestion (`{FIXED [Origin_Airport], [Dep_Hour] : AVG([Dep_Delay])}`), and models a **Turnaround Buffer What-If Simulator** (`+5` to `+20 mins`).

![Tail-Chain Delay Decomposition](images/01_cascade_decomposition_by_leg.png)

---

## Executive Readout (`80,000` Sequential Flight Legs, `seed=42`)

- **Network Scale**: `80,000` daily flight legs (`2025-01-01` to `2025-03-25`) across `240` aircraft tails, `12` major US hubs/focus cities (`ATL`, `ORD`, `DFW`, `DEN`, `LAX`, `JFK`, `SFO`, `SEA`, `CLT`, `LAS`, `PHX`, `MCO`), and `6` carriers (`DL`, `AA`, `UA`, `WN`, `B6`, `AS`).
- **On-Time Departure (<15m)**: **`83.06%`** (`16.93%` departure delay >=15m; `16.23%` arrival delay >=15m; `6.24` mins mean departure delay).
- **Root-Cause vs Inherited Cascade Split**: Across all positive departure delay minutes, **`29.95%`** (`2.25` mins/flight) are **Inherited Turnaround Delays** propagated from a late incoming aircraft via `LAG(arr_delay)`, while **`70.05%`** (`5.27` mins/flight) originate at the departure station.
- **Afternoon Bank Amplification (`14:00+`, `20,309` legs)**: Departure delay >=15m climbs to **`25.49%`** (`10.47` mins mean delay), and Inherited Turnaround share rises to **`37.67%`**.
- **Peak Hub-Hour Hotspot** (`>=15` departures): **`ORD` at `18:00`** averages **`17.20` mins** departure delay (`+9.09` mins above `ORD`'s `8.11`m baseline; `36.0%` delayed >=15m).

---

## Tail-Chain Cascade Progression (`Leg 1` → `Leg 5`)

Computed via DuckDB window functions (`ROW_NUMBER()` and `LAG(arr_delay) OVER (PARTITION BY tail_num, flight_date ORDER BY crs_dep_time)`) in [`sql/prep_airline_cascades.sql`](sql/prep_airline_cascades.sql):

| Daily Leg Seq | Flight Legs | On-Time Dep (<15m) | Mean Dep Delay | Mean Root-Cause Origin | Mean Inherited Turnaround | Inherited Delay Share |
|---:|---:|---:|---:|---:|---:|---:|
| **Leg 1** | 20,086 | 90.35% | 2.66m | 4.16m | 0.00m | **0.00%** |
| **Leg 2** | 20,086 | 86.11% | 4.70m | 4.24m | 1.81m | **29.92%** |
| **Leg 3** | 20,086 | 80.76% | 7.38m | 5.77m | 2.82m | **32.81%** |
| **Leg 4** | 14,517 | 75.88% | 9.79m | 6.86m | 4.01m | **36.90%** |
| **Leg 5** | 5,225 | 72.19% | 11.58m | 7.08m | 5.53m | **43.86%** |

---

## Hub-Hour FIXED LOD Benchmarks & Geospatial Footprint

![Hub-Hour FIXED LOD Heatmap](images/02_hub_hour_lod_heatmap.png)

![Carrier BTS Causes and US Hub Map](images/04_carrier_bts_causes_and_hub_map.png)

- **Most Congested Hubs (Mean Departure Delay)**: `ORD` (`8.11m`, `79.42%` OTP), `DFW` (`7.00m`, `81.62%` OTP), `ATL` (`6.94m`, `81.93%` OTP), `JFK` (`6.82m`, `81.91%` OTP), `DEN` (`6.81m`, `81.86%` OTP).
- **Carrier OTP & 5 BTS Delay Causes**: `AS` leads at `86.35%` OTP (`4.66m` mean delay), followed by `DL` (`84.91%`, `5.31m`), `WN` (`83.26%`, `6.13m`), `UA` (`82.49%`, `6.52m`), `AA` (`81.36%`, `7.07m`), and `B6` (`80.34%`, `7.60m`).

---

## Turnaround Buffer What-If Simulator (`+0` to `+20 mins`)

![Turnaround Buffer What-If Simulator](images/03_turnaround_buffer_simulator.png)

Propagating added ground turnaround buffer leg-by-leg across each daily tail chain in [`airkit/engine.py`](airkit/engine.py) captures true compounding afternoon cascade relief:

| Added Buffer | Network OTP (<15m) | Afternoon (`14:00+`) Delayed >=15m | Afternoon Cascade Flights Absorbed | Afternoon Inherited Mins Absorbed |
|---:|---:|---:|---:|---:|
| **Baseline (+0m)** | 83.06% | 25.49% (5,176 flts) | 0 (0.00%) | 0.0m (0.00%) |
| **+5 mins** | 84.32% | 23.01% (4,674 flts) | 528 (**28.49%**) | 26,180.1m (**29.68%**) |
| **+10 mins** | 85.24% | 21.24% (4,314 flts) | 892 (**48.14%**) | 43,238.0m (**49.02%**) |
| **+15 mins** | 85.84% | 20.09% (4,080 flts) | 1,135 (**61.25%**) | 55,123.2m (**62.49%**) |
| **+20 mins** | 86.29% | 19.25% (3,909 flts) | 1,319 (**71.18%**) | 63,453.4m (**71.93%**) |

---

## Project Structure & Quickstart

```text
├── airkit/
│   ├── config.py          # 12 US hubs (lat/lon), 6 carriers, scenario constants
│   ├── simulate.py        # Raw BTS/Kaggle CSV auto-loader & 80k tail-chain simulator
│   ├── engine.py          # DuckDB SQL runner & leg-by-leg turnaround buffer simulator
│   └── pipeline.py        # Exports Tableau CSVs, readout_snapshot.json, & 4 PNG charts
├── sql/
│   └── prep_airline_cascades.sql  # LAG() cascade decomposition & FIXED LOD views
├── tableau/
│   └── tableau_airline_hub_spec.md # 4-sheet Tableau Public dashboard build guide
├── tests/
│   └── test_airline_cockpit.py    # 5 unit tests covering invariants & buffer simulation
├── app.py                 # Interactive Streamlit cockpit
└── assets/
    └── readout_snapshot.json
```

### Run Pipeline, Cockpit & Tests

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate 80k legs (or auto-load CSV from data/raw/), run DuckDB SQL, export CSVs & PNGs
python -m airkit.pipeline

# 2. Run unit test suite (5 passed in 3.93s)
pytest -v

# 3. Launch interactive Streamlit cockpit
streamlit run app.py
```

For Tableau Public dashboard assembly using the exported files in `data/export/`, see [`tableau/tableau_airline_hub_spec.md`](tableau/tableau_airline_hub_spec.md).
