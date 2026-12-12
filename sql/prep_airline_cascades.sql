-- DuckDB SQL Pipeline: Tail-Chain Cascade Decomposition, Hub-Hour FIXED LOD Benchmarks, & Geospatial Views

CREATE OR REPLACE TABLE fact_flight_legs AS
WITH ordered_legs AS (
    SELECT
        flight_id,
        CAST(flight_date AS DATE) AS flight_date,
        STRFTIME(CAST(flight_date AS DATE), '%Y-%m') AS flight_month,
        carrier_code,
        carrier_name,
        tail_num,
        origin_airport,
        dest_airport,
        origin_city,
        origin_state,
        CAST(origin_lat AS DOUBLE) AS origin_lat,
        CAST(origin_lon AS DOUBLE) AS origin_lon,
        CAST(dest_lat AS DOUBLE) AS dest_lat,
        CAST(dest_lon AS DOUBLE) AS dest_lon,
        hub_tier,
        CAST(crs_dep_time AS INTEGER) AS crs_dep_time,
        CAST(crs_arr_time AS INTEGER) AS crs_arr_time,
        CAST(dep_hour AS INTEGER) AS dep_hour,
        CAST(scheduled_block_mins AS INTEGER) AS scheduled_block_mins,
        CAST(scheduled_turnaround_mins AS INTEGER) AS scheduled_turnaround_mins,
        ROUND(CAST(dep_delay AS DOUBLE), 1) AS dep_delay,
        ROUND(CAST(arr_delay AS DOUBLE), 1) AS arr_delay,
        ROUND(CAST(carrier_delay AS DOUBLE), 1) AS carrier_delay,
        ROUND(CAST(weather_delay AS DOUBLE), 1) AS weather_delay,
        ROUND(CAST(nas_delay AS DOUBLE), 1) AS nas_delay,
        ROUND(CAST(security_delay AS DOUBLE), 1) AS security_delay,
        ROUND(CAST(late_aircraft_delay AS DOUBLE), 1) AS late_aircraft_delay,
        ROW_NUMBER() OVER (
            PARTITION BY tail_num, CAST(flight_date AS DATE)
            ORDER BY CAST(crs_dep_time AS INTEGER)
        ) AS leg_seq,
        COALESCE(
            LAG(ROUND(CAST(arr_delay AS DOUBLE), 1)) OVER (
                PARTITION BY tail_num, CAST(flight_date AS DATE)
                ORDER BY CAST(crs_dep_time AS INTEGER)
            ),
            0.0
        ) AS prev_arr_delay,
        LAG(origin_airport) OVER (
            PARTITION BY tail_num, CAST(flight_date AS DATE)
            ORDER BY CAST(crs_dep_time AS INTEGER)
        ) AS prev_origin_airport
    FROM raw_flight_legs
    WHERE flight_id IS NOT NULL
),
decomposed AS (
    SELECT
        *,
        ROUND(
            CASE
                WHEN leg_seq > 1 AND dep_delay > 0.0 AND prev_arr_delay > 0.0 THEN
                    LEAST(
                        dep_delay,
                        prev_arr_delay,
                        CASE
                            WHEN late_aircraft_delay > 0.0 THEN late_aircraft_delay
                            ELSE GREATEST(prev_arr_delay - 10.0, 0.0)
                        END
                    )
                ELSE 0.0
            END,
            1
        ) AS inherited_delay_mins
    FROM ordered_legs
)
SELECT
    flight_id,
    flight_date,
    flight_month,
    carrier_code,
    carrier_name,
    tail_num,
    leg_seq,
    origin_airport,
    dest_airport,
    prev_origin_airport,
    origin_city,
    origin_state,
    origin_lat,
    origin_lon,
    dest_lat,
    dest_lon,
    hub_tier,
    crs_dep_time,
    crs_arr_time,
    dep_hour,
    CASE
        WHEN dep_hour < 11 THEN 'Morning Bank (05-10)'
        WHEN dep_hour < 14 THEN 'Midday Bank (11-13)'
        WHEN dep_hour < 19 THEN 'Afternoon Wave (14-18)'
        ELSE 'Evening Bank (19-23)'
    END AS departure_bank,
    CASE WHEN dep_hour >= 14 THEN 1 ELSE 0 END AS afternoon_bank_flag,
    scheduled_block_mins,
    scheduled_turnaround_mins,
    dep_delay,
    arr_delay,
    prev_arr_delay,
    inherited_delay_mins,
    ROUND(GREATEST(dep_delay, 0.0) - inherited_delay_mins, 1) AS root_cause_origin_mins,
    CASE WHEN dep_delay >= 15.0 THEN 1 ELSE 0 END AS dep_delay_15_flag,
    CASE WHEN arr_delay >= 15.0 THEN 1 ELSE 0 END AS arr_delay_15_flag,
    CASE
        WHEN dep_delay < 15.0 THEN 'On-Time (<15m)'
        WHEN inherited_delay_mins > (GREATEST(dep_delay, 0.0) - inherited_delay_mins) THEN 'Inherited Turnaround Cascade'
        ELSE 'Root-Cause Origin Delay'
    END AS delay_source_type,
    carrier_delay,
    weather_delay,
    nas_delay,
    security_delay,
    late_aircraft_delay
FROM decomposed;


-- View 1: Executive Network KPIs by Month
CREATE OR REPLACE VIEW v_executive_network_kpis AS
SELECT
    flight_month,
    COUNT(*) AS flight_legs,
    ROUND((1.0 - AVG(dep_delay_15_flag)) * 100.0, 2) AS on_time_dep_pct,
    ROUND(AVG(dep_delay_15_flag) * 100.0, 2) AS dep_delay_15_pct,
    ROUND(AVG(arr_delay_15_flag) * 100.0, 2) AS arr_delay_15_pct,
    ROUND(AVG(dep_delay), 2) AS avg_dep_delay_mins,
    ROUND(AVG(arr_delay), 2) AS avg_arr_delay_mins,
    ROUND(AVG(root_cause_origin_mins), 2) AS avg_root_cause_mins,
    ROUND(AVG(inherited_delay_mins), 2) AS avg_inherited_delay_mins,
    ROUND(
        SUM(inherited_delay_mins) * 100.0 / NULLIF(SUM(GREATEST(dep_delay, 0.0)), 0.0),
        2
    ) AS inherited_delay_share_pct
FROM fact_flight_legs
GROUP BY flight_month
ORDER BY flight_month;


-- View 2: Hub Geospatial Summary (Tableau Symbol Map & Hub Ranking)
CREATE OR REPLACE VIEW v_hub_geospatial_summary AS
SELECT
    origin_airport,
    origin_city,
    origin_state,
    origin_lat,
    origin_lon,
    hub_tier,
    COUNT(*) AS departures,
    ROUND((1.0 - AVG(dep_delay_15_flag)) * 100.0, 2) AS on_time_dep_pct,
    ROUND(AVG(dep_delay_15_flag) * 100.0, 2) AS dep_delay_15_pct,
    ROUND(AVG(dep_delay), 2) AS avg_dep_delay_mins,
    ROUND(AVG(root_cause_origin_mins), 2) AS avg_root_cause_mins,
    ROUND(AVG(inherited_delay_mins), 2) AS avg_inherited_delay_mins,
    ROUND(
        SUM(inherited_delay_mins) * 100.0 / NULLIF(SUM(GREATEST(dep_delay, 0.0)), 0.0),
        2
    ) AS inherited_delay_share_pct,
    ROUND(AVG(carrier_delay), 2) AS avg_carrier_delay_mins,
    ROUND(AVG(weather_delay), 2) AS avg_weather_delay_mins,
    ROUND(AVG(nas_delay), 2) AS avg_nas_delay_mins,
    ROUND(AVG(late_aircraft_delay), 2) AS avg_late_aircraft_delay_mins
FROM fact_flight_legs
GROUP BY origin_airport, origin_city, origin_state, origin_lat, origin_lon, hub_tier
ORDER BY avg_dep_delay_mins DESC;


-- View 3: Hub x Departure Hour Benchmark (Equivalent to Tableau {FIXED [Origin_Airport], [Dep_Hour] : AVG([Dep_Delay])})
CREATE OR REPLACE VIEW v_hub_hour_lod_benchmark AS
WITH hub_base AS (
    SELECT
        origin_airport,
        ROUND(AVG(dep_delay), 2) AS hub_overall_avg_dep_delay
    FROM fact_flight_legs
    GROUP BY origin_airport
)
SELECT
    f.origin_airport,
    f.hub_tier,
    f.dep_hour,
    COUNT(*) AS departures,
    ROUND(AVG(f.dep_delay), 2) AS hub_hour_avg_dep_delay,
    b.hub_overall_avg_dep_delay,
    ROUND(AVG(f.dep_delay) - b.hub_overall_avg_dep_delay, 2) AS vs_hub_baseline_mins,
    ROUND(AVG(f.dep_delay_15_flag) * 100.0, 2) AS dep_delay_15_pct,
    ROUND(AVG(f.root_cause_origin_mins), 2) AS avg_root_cause_mins,
    ROUND(AVG(f.inherited_delay_mins), 2) AS avg_inherited_delay_mins
FROM fact_flight_legs f
JOIN hub_base b ON f.origin_airport = b.origin_airport
GROUP BY f.origin_airport, f.hub_tier, f.dep_hour, b.hub_overall_avg_dep_delay
ORDER BY f.origin_airport, f.dep_hour;


-- View 4: Daily Aircraft Leg Sequence Cascade Progression (Leg 1 -> Leg 5)
CREATE OR REPLACE VIEW v_leg_sequence_cascade AS
SELECT
    leg_seq,
    COUNT(*) AS flight_legs,
    ROUND((1.0 - AVG(dep_delay_15_flag)) * 100.0, 2) AS on_time_dep_pct,
    ROUND(AVG(dep_delay_15_flag) * 100.0, 2) AS dep_delay_15_pct,
    ROUND(AVG(dep_delay), 2) AS avg_dep_delay_mins,
    ROUND(AVG(root_cause_origin_mins), 2) AS avg_root_cause_mins,
    ROUND(AVG(inherited_delay_mins), 2) AS avg_inherited_delay_mins,
    ROUND(
        SUM(inherited_delay_mins) * 100.0 / NULLIF(SUM(GREATEST(dep_delay, 0.0)), 0.0),
        2
    ) AS inherited_delay_share_pct,
    ROUND(
        AVG(CASE WHEN delay_source_type = 'Inherited Turnaround Cascade' THEN 1.0 ELSE 0.0 END) * 100.0,
        2
    ) AS cascade_delayed_flight_pct
FROM fact_flight_legs
GROUP BY leg_seq
ORDER BY leg_seq;


-- View 5: Carrier Benchmarking & 5 Standard BTS Delay Causes
CREATE OR REPLACE VIEW v_carrier_cause_breakdown AS
SELECT
    carrier_code,
    carrier_name,
    COUNT(*) AS flight_legs,
    ROUND((1.0 - AVG(dep_delay_15_flag)) * 100.0, 2) AS on_time_dep_pct,
    ROUND(AVG(dep_delay_15_flag) * 100.0, 2) AS dep_delay_15_pct,
    ROUND(AVG(dep_delay), 2) AS avg_dep_delay_mins,
    ROUND(AVG(arr_delay), 2) AS avg_arr_delay_mins,
    ROUND(AVG(carrier_delay), 2) AS avg_carrier_delay_mins,
    ROUND(AVG(weather_delay), 2) AS avg_weather_delay_mins,
    ROUND(AVG(nas_delay), 2) AS avg_nas_delay_mins,
    ROUND(AVG(security_delay), 2) AS avg_security_delay_mins,
    ROUND(AVG(late_aircraft_delay), 2) AS avg_late_aircraft_delay_mins,
    ROUND(
        SUM(inherited_delay_mins) * 100.0 / NULLIF(SUM(GREATEST(dep_delay, 0.0)), 0.0),
        2
    ) AS inherited_delay_share_pct
FROM fact_flight_legs
GROUP BY carrier_code, carrier_name
ORDER BY avg_dep_delay_mins DESC;


-- View 6: Daily Network Trend
CREATE OR REPLACE VIEW v_daily_network_trend AS
SELECT
    flight_date,
    COUNT(*) AS flight_legs,
    ROUND((1.0 - AVG(dep_delay_15_flag)) * 100.0, 2) AS on_time_dep_pct,
    ROUND(AVG(dep_delay_15_flag) * 100.0, 2) AS dep_delay_15_pct,
    ROUND(AVG(dep_delay), 2) AS avg_dep_delay_mins,
    ROUND(AVG(root_cause_origin_mins), 2) AS avg_root_cause_mins,
    ROUND(AVG(inherited_delay_mins), 2) AS avg_inherited_delay_mins
FROM fact_flight_legs
GROUP BY flight_date
ORDER BY flight_date;
