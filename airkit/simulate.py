"""Auto-loader for raw BTS/Kaggle flight CSVs and deterministic 80k tail-chain simulator."""

from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path
import numpy as np
import pandas as pd

from .config import AIRPORTS, CARRIERS, DEFAULT_SEED, RAW_DIR, TARGET_LEGS


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in statute miles between two coordinates."""
    r = 3958.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _mins_to_hhmm(total_mins: int) -> int:
    """Convert minutes from midnight (wrapped at 24h) into HHMM integer."""
    total_mins = int(total_mins) % (24 * 60)
    hh = total_mins // 60
    mm = total_mins % 60
    return hh * 100 + mm


def _normalize_external_bts_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize an external U.S. BTS / Kaggle airline CSV into the cockpit schema."""
    col_map = {c.lower().strip(): c for c in df.columns}

    def _pick(*candidates: str, default=None):
        for cand in candidates:
            if cand in col_map:
                return df[col_map[cand]]
        if isinstance(default, pd.Series):
            return default
        return pd.Series(default, index=df.index)

    flight_date = pd.to_datetime(_pick("flight_date", "fl_date", "date")).dt.strftime("%Y-%m-%d")
    carrier_code = _pick("carrier_code", "op_unique_carrier", "op_carrier", "airline", default="DL").astype(str).str.strip()
    tail_num = _pick("tail_num", "tail_number", default="N000XX").astype(str).str.strip()
    origin = _pick("origin_airport", "origin", "origin_iata").astype(str).str.strip().str.upper()
    dest = _pick("dest_airport", "dest", "destination", "dest_iata").astype(str).str.strip().str.upper()

    crs_dep_raw = pd.to_numeric(_pick("crs_dep_time", "scheduled_departure", "dep_time"), errors="coerce").fillna(800).astype(int)
    crs_arr_raw = pd.to_numeric(_pick("crs_arr_time", "scheduled_arrival", "arr_time"), errors="coerce").fillna(1000).astype(int)

    dep_delay = pd.to_numeric(_pick("dep_delay", "departure_delay"), errors="coerce").fillna(0.0)
    arr_delay = pd.to_numeric(_pick("arr_delay", "arrival_delay"), errors="coerce").fillna(dep_delay)

    carrier_delay = pd.to_numeric(_pick("carrier_delay"), errors="coerce").fillna(0.0).clip(lower=0.0)
    weather_delay = pd.to_numeric(_pick("weather_delay"), errors="coerce").fillna(0.0).clip(lower=0.0)
    nas_delay = pd.to_numeric(_pick("nas_delay"), errors="coerce").fillna(0.0).clip(lower=0.0)
    security_delay = pd.to_numeric(_pick("security_delay"), errors="coerce").fillna(0.0).clip(lower=0.0)
    late_aircraft_delay = pd.to_numeric(_pick("late_aircraft_delay"), errors="coerce").fillna(0.0).clip(lower=0.0)

    out = pd.DataFrame(
        {
            "flight_id": [f"FL-{i+1:06d}" for i in range(len(df))],
            "flight_date": flight_date,
            "carrier_code": carrier_code,
            "carrier_name": carrier_code.map(lambda c: str(CARRIERS.get(c, {}).get("name", c))),
            "tail_num": tail_num,
            "origin_airport": origin,
            "dest_airport": dest,
            "origin_city": origin.map(lambda a: str(AIRPORTS.get(a, {}).get("city", a))),
            "origin_state": origin.map(lambda a: str(AIRPORTS.get(a, {}).get("state", "US"))),
            "origin_lat": pd.to_numeric(_pick("origin_lat", default=origin.map(lambda a: AIRPORTS.get(a, {}).get("lat", 39.8))), errors="coerce"),
            "origin_lon": pd.to_numeric(_pick("origin_lon", default=origin.map(lambda a: AIRPORTS.get(a, {}).get("lon", -98.5))), errors="coerce"),
            "dest_lat": pd.to_numeric(_pick("dest_lat", default=dest.map(lambda a: AIRPORTS.get(a, {}).get("lat", 39.8))), errors="coerce"),
            "dest_lon": pd.to_numeric(_pick("dest_lon", default=dest.map(lambda a: AIRPORTS.get(a, {}).get("lon", -98.5))), errors="coerce"),
            "hub_tier": origin.map(lambda a: str(AIRPORTS.get(a, {}).get("hub_tier", "Regional"))),
            "crs_dep_time": crs_dep_raw,
            "crs_arr_time": crs_arr_raw,
            "dep_hour": (crs_dep_raw // 100).clip(0, 23),
            "scheduled_block_mins": pd.to_numeric(_pick("scheduled_block_mins", "crs_elapsed_time", default=120), errors="coerce").fillna(120).astype(int),
            "scheduled_turnaround_mins": pd.to_numeric(_pick("scheduled_turnaround_mins", default=48), errors="coerce").fillna(48).astype(int),
            "dep_delay": dep_delay.round(1),
            "arr_delay": arr_delay.round(1),
            "carrier_delay": carrier_delay.round(1),
            "weather_delay": weather_delay.round(1),
            "nas_delay": nas_delay.round(1),
            "security_delay": security_delay.round(1),
            "late_aircraft_delay": late_aircraft_delay.round(1),
        }
    )
    return out.dropna(subset=["flight_date", "tail_num", "origin_airport", "dest_airport"]).reset_index(drop=True)


def simulate_flight_legs(n_legs: int = TARGET_LEGS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Deterministically simulate sequential daily aircraft tail chains across major US hubs."""
    rng = np.random.default_rng(seed)

    airport_codes = list(AIRPORTS.keys())
    airport_weights = np.array([float(AIRPORTS[a]["weight"]) for a in airport_codes])
    airport_weights /= airport_weights.sum()

    # Precompute pairwise flight block times (minutes)
    block_lookup: dict[tuple[str, str], int] = {}
    for a1 in airport_codes:
        for a2 in airport_codes:
            if a1 == a2:
                continue
            miles = _haversine_miles(
                float(AIRPORTS[a1]["lat"]),
                float(AIRPORTS[a1]["lon"]),
                float(AIRPORTS[a2]["lat"]),
                float(AIRPORTS[a2]["lon"]),
            )
            # ~460 mph cruise + 28m taxi/climb/descent
            block_lookup[(a1, a2)] = int(max(65, min(330, round(miles / 7.7 + 28))))

    carrier_codes = list(CARRIERS.keys())
    carrier_weights = np.array([float(CARRIERS[c]["weight"]) for c in carrier_codes])
    carrier_weights /= carrier_weights.sum()

    # Build fleet of 240 active tail numbers allocated proportionally across 6 carriers
    fleet: list[tuple[str, str]] = []
    carrier_counts = np.round(carrier_weights * 240).astype(int)
    carrier_counts[0] += 240 - int(carrier_counts.sum())
    for c_code, cnt in zip(carrier_codes, carrier_counts):
        for idx in range(1, int(cnt) + 1):
            fleet.append((f"N{100 + idx:03d}{c_code}", c_code))

    # Pre-allocate buffers for fast, deterministic row generation
    rows: list[dict[str, object]] = []
    start_date = date(2025, 1, 1)
    day_offset = 0
    leg_counter = 0

    while len(rows) < n_legs:
        cur_date_str = (start_date + timedelta(days=day_offset)).isoformat()
        day_offset += 1
        is_weekend = ((start_date + timedelta(days=day_offset - 1)).weekday() >= 5)
        day_weather_mult = 1.18 if rng.random() < 0.22 else 0.94

        # Shuffle fleet order deterministically each day for realistic rotation mix
        order_idx = rng.permutation(len(fleet))
        for f_idx in order_idx:
            if len(rows) >= n_legs:
                break
            tail_num, c_code = fleet[f_idx]
            c_meta = CARRIERS[c_code]
            c_hubs = list(c_meta["primary_hubs"])  # type: ignore[arg-type]
            c_delay_factor = float(c_meta["carrier_delay_factor"])
            c_turn_disc = float(c_meta["turn_discipline"])

            # Each tail flies 3 to 5 chained legs per day
            remaining = n_legs - len(rows)
            if remaining <= 5 and remaining >= 3:
                num_legs = remaining
            else:
                num_legs = int(rng.choice([3, 4, 5], p=[0.28, 0.46, 0.26]))
                if remaining < num_legs:
                    num_legs = remaining

            # Leg 1 departs early morning between 05:20 and 07:20 (320..440 mins)
            cur_dep_mins = int(rng.integers(320, 440))
            prev_dep_mins = -1
            cur_origin = str(rng.choice(c_hubs))
            prev_arr_delay = 0.0
            incoming_turn = 0

            for leg_idx in range(1, num_legs + 1):
                # Pick destination (hub-and-spoke bias: return to carrier hub often on even legs)
                if cur_origin not in c_hubs and rng.random() < 0.72:
                    dest_candidates = [h for h in c_hubs if h != cur_origin]
                    cur_dest = str(rng.choice(dest_candidates))
                else:
                    dest_candidates = [a for a in airport_codes if a != cur_origin]
                    dest_probs = np.array([float(AIRPORTS[a]["weight"]) for a in dest_candidates])
                    dest_probs /= dest_probs.sum()
                    cur_dest = str(rng.choice(dest_candidates, p=dest_probs))

                # Shorter/medium legs when 4-5 legs are scheduled so all stay within the same day
                block_mins = block_lookup[(cur_origin, cur_dest)]
                max_block = 165 if num_legs == 5 else (210 if num_legs == 4 else 330)
                if block_mins > max_block:
                    short_cands = [a for a in airport_codes if a != cur_origin and block_lookup[(cur_origin, a)] <= max_block]
                    if short_cands:
                        cur_dest = str(rng.choice(short_cands))
                        block_mins = block_lookup[(cur_origin, cur_dest)]

                # Guarantee strictly increasing crs_dep_time within the same flight_date
                if cur_dep_mins <= prev_dep_mins:
                    cur_dep_mins = prev_dep_mins + 30
                if cur_dep_mins > 1425:
                    cur_dep_mins = max(prev_dep_mins + 5, 1425)
                prev_dep_mins = cur_dep_mins

                dep_hour = min(23, cur_dep_mins // 60)
                crs_dep_time = _mins_to_hhmm(cur_dep_mins)
                crs_arr_time = _mins_to_hhmm(cur_dep_mins + block_mins)

                orig_meta = AIRPORTS[cur_origin]
                dest_meta = AIRPORTS[cur_dest]
                cong = float(orig_meta["congestion"])
                wx_risk = float(orig_meta["weather_risk"])
                turn_tight = float(orig_meta["turn_tightness"])

                # Scheduled turnaround before this leg (0 on first leg of day)
                if leg_idx == 1:
                    sched_turn = 0
                    turn_slack = 999.0
                else:
                    # Realistic hub turns: 38..62 mins; minimum ground turn ~31..35 mins
                    sched_turn = incoming_turn
                    min_required_turn = 31.0 * turn_tight * c_turn_disc
                    turn_slack = max(4.0, sched_turn - min_required_turn)

                # Afternoon / evening airspace congestion wave (peaks 14:00 - 21:00)
                if 14 <= dep_hour <= 20:
                    tod_wave = 1.48
                elif 11 <= dep_hour <= 13 or dep_hour >= 21:
                    tod_wave = 1.15
                else:
                    tod_wave = 0.78

                weekend_mult = 0.93 if is_weekend else 1.04

                # 1. Intrinsic Root-Cause Delays at Origin
                p_carrier = min(0.28, 0.085 * c_delay_factor * cong * tod_wave * weekend_mult)
                carrier_d = float(rng.gamma(shape=1.6, scale=14.5)) if rng.random() < p_carrier else 0.0

                p_weather = min(0.18, 0.032 * wx_risk * day_weather_mult * (1.35 if dep_hour >= 13 else 0.85))
                weather_d = float(rng.gamma(shape=1.5, scale=22.0)) if rng.random() < p_weather else 0.0

                p_nas = min(0.32, 0.065 * cong * tod_wave * (1.20 if float(dest_meta["congestion"]) > 1.25 else 0.95))
                nas_d = float(rng.gamma(shape=1.4, scale=13.0)) if rng.random() < p_nas else 0.0

                security_d = float(rng.gamma(shape=1.2, scale=8.0)) if rng.random() < 0.004 else 0.0

                intrinsic_delay = carrier_d + weather_d + nas_d + security_d

                # 2. Tail-Chain Inherited Turnaround Delay from previous leg
                if leg_idx > 1 and prev_arr_delay > turn_slack:
                    late_aircraft_d = prev_arr_delay - turn_slack
                else:
                    late_aircraft_d = 0.0

                # Combine into departure delay (early pushback -5..-1m when zero delays occur)
                total_pos_delay = intrinsic_delay + late_aircraft_d
                if total_pos_delay > 0.5:
                    dep_delay = round(total_pos_delay, 1)
                else:
                    dep_delay = round(float(rng.uniform(-5.0, 2.0)), 1)

                # En-route / taxi-in recovery or slight ATC stretch
                enroute_delta = float(rng.normal(-1.8 if dep_delay > 15 else -0.8, 4.2))
                arr_delay = round(dep_delay + enroute_delta, 1)

                # Standard BTS delay cause attribution (non-zero on delayed arrivals >= 15m,
                # while keeping raw cause minutes aligned cleanly)
                carrier_d = round(carrier_d, 1)
                weather_d = round(weather_d, 1)
                nas_d = round(nas_d, 1)
                security_d = round(security_d, 1)
                late_aircraft_d = round(late_aircraft_d, 1)

                leg_counter += 1
                rows.append(
                    {
                        "flight_id": f"FL-{leg_counter:06d}",
                        "flight_date": cur_date_str,
                        "carrier_code": c_code,
                        "carrier_name": str(c_meta["name"]),
                        "tail_num": tail_num,
                        "origin_airport": cur_origin,
                        "dest_airport": cur_dest,
                        "origin_city": str(orig_meta["city"]),
                        "origin_state": str(orig_meta["state"]),
                        "origin_lat": float(orig_meta["lat"]),
                        "origin_lon": float(orig_meta["lon"]),
                        "dest_lat": float(dest_meta["lat"]),
                        "dest_lon": float(dest_meta["lon"]),
                        "hub_tier": str(orig_meta["hub_tier"]),
                        "crs_dep_time": crs_dep_time,
                        "crs_arr_time": crs_arr_time,
                        "dep_hour": dep_hour,
                        "scheduled_block_mins": block_mins,
                        "scheduled_turnaround_mins": sched_turn,
                        "dep_delay": dep_delay,
                        "arr_delay": arr_delay,
                        "carrier_delay": carrier_d,
                        "weather_delay": weather_d,
                        "nas_delay": nas_d,
                        "security_delay": security_d,
                        "late_aircraft_delay": late_aircraft_d,
                    }
                )

                # Advance aircraft state to next leg in the daily chain
                prev_arr_delay = arr_delay
                incoming_turn = int(rng.integers(38, 63))
                cur_dep_mins = cur_dep_mins + block_mins + incoming_turn
                cur_origin = cur_dest

    return pd.DataFrame(rows)


def load_raw_flight_legs(
    raw_dir: Path = RAW_DIR,
    n_legs: int = TARGET_LEGS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Load raw U.S. BTS / Kaggle CSV from data/raw/ if present, else deterministically simulate."""
    csv_files = sorted(Path(raw_dir).glob("*.csv"))
    if csv_files:
        raw_df = pd.read_csv(csv_files[0])
        return _normalize_external_bts_csv(raw_df)
    return simulate_flight_legs(n_legs=n_legs, seed=seed)
