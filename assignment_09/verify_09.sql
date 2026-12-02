-- Query 1: Row count and date range
SELECT
  COUNT(*)  AS total_rows,
  MIN(date) AS earliest_date,
  MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-12-01


-- Query 2: Missing values
SELECT COUNT(*) AS rows_with_nulls
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum  IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result:
-- rows_with_nulls
-- 0


-- Do my SQL results match my Python results from Step 4?
-- Not exactly. My Step 4 Python results (365 rows, latest date 2023-12-31) came from
-- before I ran warmup_09.py. After running it, the SQL query shows 366 rows and a
-- latest date of 2026-12-01. The Python and SQL results agree once they are run
-- against the same table state.

-- Is the row count exactly what I expected for one year of daily data? Is the
-- latest date what I expected?
-- No. I expected 365 rows and a latest date of 2023-12-31, but there is one extra
-- row dated 2026-12-01. It comes from insert_test_record in warmup_09.py, which
-- inserted a row with the date I ran it into weather_raw. The other place I wrote
-- rows to weather_raw was the upsert in project_09.py, which loads only the 365
-- dates of 2023.