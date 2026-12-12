"""Configuration constants, airport coordinates, carrier metadata, and paths."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
EXPORT_DIR = DATA_DIR / "export"
SQL_DIR = ROOT_DIR / "sql"
ASSETS_DIR = ROOT_DIR / "assets"
IMAGES_DIR = ROOT_DIR / "images"

SQL_PREP_PATH = SQL_DIR / "prep_airline_cascades.sql"
CLEAN_CSV_PATH = EXPORT_DIR / "fact_flight_legs_clean.csv"
SNAPSHOT_JSON = ASSETS_DIR / "readout_snapshot.json"

TARGET_LEGS = 80_000
DEFAULT_SEED = 42
DOT_DELAY_THRESHOLD_MINS = 15.0
AFTERNOON_START_HOUR = 14
TURNAROUND_BUFFER_SCENARIOS = [0, 5, 10, 15, 20]

# Major US hubs & focus cities with coordinates for Tableau geospatial mapping
AIRPORTS: dict[str, dict[str, object]] = {
    "ATL": {
        "name": "Hartsfield-Jackson Atlanta Intl",
        "city": "Atlanta",
        "state": "GA",
        "lat": 33.6407,
        "lon": -84.4277,
        "hub_tier": "Mega Hub",
        "weight": 1.30,
        "congestion": 1.18,
        "weather_risk": 1.12,
        "turn_tightness": 1.05,
    },
    "ORD": {
        "name": "Chicago O'Hare Intl",
        "city": "Chicago",
        "state": "IL",
        "lat": 41.9742,
        "lon": -87.9073,
        "hub_tier": "Mega Hub",
        "weight": 1.22,
        "congestion": 1.38,
        "weather_risk": 1.42,
        "turn_tightness": 1.15,
    },
    "DFW": {
        "name": "Dallas/Fort Worth Intl",
        "city": "Dallas",
        "state": "TX",
        "lat": 32.8998,
        "lon": -97.0403,
        "hub_tier": "Mega Hub",
        "weight": 1.18,
        "congestion": 1.20,
        "weather_risk": 1.22,
        "turn_tightness": 1.08,
    },
    "DEN": {
        "name": "Denver Intl",
        "city": "Denver",
        "state": "CO",
        "lat": 39.8561,
        "lon": -104.6737,
        "hub_tier": "Mega Hub",
        "weight": 1.15,
        "congestion": 1.16,
        "weather_risk": 1.28,
        "turn_tightness": 1.06,
    },
    "LAX": {
        "name": "Los Angeles Intl",
        "city": "Los Angeles",
        "state": "CA",
        "lat": 33.9416,
        "lon": -118.4085,
        "hub_tier": "Mega Hub",
        "weight": 1.08,
        "congestion": 1.24,
        "weather_risk": 0.90,
        "turn_tightness": 1.02,
    },
    "JFK": {
        "name": "John F. Kennedy Intl",
        "city": "New York",
        "state": "NY",
        "lat": 40.6413,
        "lon": -73.7781,
        "hub_tier": "Mega Hub",
        "weight": 0.95,
        "congestion": 1.45,
        "weather_risk": 1.25,
        "turn_tightness": 1.18,
    },
    "SFO": {
        "name": "San Francisco Intl",
        "city": "San Francisco",
        "state": "CA",
        "lat": 37.6213,
        "lon": -122.3790,
        "hub_tier": "Major Hub",
        "weight": 0.90,
        "congestion": 1.32,
        "weather_risk": 1.26,
        "turn_tightness": 1.10,
    },
    "SEA": {
        "name": "Seattle-Tacoma Intl",
        "city": "Seattle",
        "state": "WA",
        "lat": 47.4502,
        "lon": -122.3088,
        "hub_tier": "Major Hub",
        "weight": 0.80,
        "congestion": 1.02,
        "weather_risk": 1.08,
        "turn_tightness": 0.94,
    },
    "CLT": {
        "name": "Charlotte Douglas Intl",
        "city": "Charlotte",
        "state": "NC",
        "lat": 35.2144,
        "lon": -80.9473,
        "hub_tier": "Major Hub",
        "weight": 0.85,
        "congestion": 1.14,
        "weather_risk": 1.04,
        "turn_tightness": 1.05,
    },
    "LAS": {
        "name": "Harry Reid Intl",
        "city": "Las Vegas",
        "state": "NV",
        "lat": 36.0840,
        "lon": -115.1537,
        "hub_tier": "Focus City",
        "weight": 0.72,
        "congestion": 1.05,
        "weather_risk": 0.72,
        "turn_tightness": 0.92,
    },
    "PHX": {
        "name": "Phoenix Sky Harbor Intl",
        "city": "Phoenix",
        "state": "AZ",
        "lat": 33.4373,
        "lon": -112.0078,
        "hub_tier": "Focus City",
        "weight": 0.74,
        "congestion": 0.98,
        "weather_risk": 0.74,
        "turn_tightness": 0.90,
    },
    "MCO": {
        "name": "Orlando Intl",
        "city": "Orlando",
        "state": "FL",
        "lat": 28.4312,
        "lon": -81.3081,
        "hub_tier": "Focus City",
        "weight": 0.76,
        "congestion": 1.12,
        "weather_risk": 1.18,
        "turn_tightness": 0.98,
    },
}

CARRIERS: dict[str, dict[str, object]] = {
    "DL": {
        "name": "Delta Air Lines",
        "weight": 0.22,
        "primary_hubs": ["ATL", "SEA", "JFK", "LAX"],
        "carrier_delay_factor": 0.84,
        "turn_discipline": 0.90,
    },
    "AA": {
        "name": "American Airlines",
        "weight": 0.21,
        "primary_hubs": ["DFW", "CLT", "PHX", "ORD", "JFK"],
        "carrier_delay_factor": 1.08,
        "turn_discipline": 1.06,
    },
    "UA": {
        "name": "United Airlines",
        "weight": 0.20,
        "primary_hubs": ["ORD", "DEN", "SFO", "LAX"],
        "carrier_delay_factor": 1.02,
        "turn_discipline": 1.02,
    },
    "WN": {
        "name": "Southwest Airlines",
        "weight": 0.18,
        "primary_hubs": ["DEN", "LAS", "PHX", "MCO", "LAX"],
        "carrier_delay_factor": 0.98,
        "turn_discipline": 1.12,
    },
    "B6": {
        "name": "JetBlue Airways",
        "weight": 0.10,
        "primary_hubs": ["JFK", "MCO", "LAX", "SFO"],
        "carrier_delay_factor": 1.18,
        "turn_discipline": 1.14,
    },
    "AS": {
        "name": "Alaska Airlines",
        "weight": 0.09,
        "primary_hubs": ["SEA", "SFO", "LAX", "LAS"],
        "carrier_delay_factor": 0.86,
        "turn_discipline": 0.92,
    },
}
