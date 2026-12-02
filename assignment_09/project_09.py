## Video: https://youtu.be/nu_vY7iN2zc

import os
import requests
from datetime import date
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

# City: Charlotte, NC
LATITUDE = 35.23
LONGITUDE = -80.84

# --- Step 1: Extract ---
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude":   LATITUDE,
    "longitude":  LONGITUDE,
    "start_date": "2023-01-01",
    "end_date":   "2023-12-31",
    "daily": [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
    ],
    "timezone": "America/New_York",
}

response = requests.get(url, params=params)
response.raise_for_status()
daily = response.json()["daily"]
print(f"Fetched {len(daily['time'])} daily records from Open-Meteo")

# --- Step 2: Transform ---
records = [
    {
        "date":               daily["time"][i],
        "temperature_2m_max": daily["temperature_2m_max"][i],
        "temperature_2m_min": daily["temperature_2m_min"][i],
        "precipitation_sum":  daily["precipitation_sum"][i],
        "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
    }
    for i in range(len(daily["time"]))
]

print(f"Prepared {len(records)} records")
print("First record:", records[0])
print("Last record: ", records[-1])

# Expected vs. actual record count:
# I expected 365 records for 2023, since it is not a leap year and there is one
# record per day from 2023-01-01 to 2023-12-31. I got 365, so there was no
# discrepancy. If the numbers had differed, one possible explanation (from the
# lesson) is that weather stations occasionally fail to record a reading, and
# Open-Meteo returns those as null (None in Python). This script keeps incomplete
# records rather than dropping them, so missing readings would show up as None
# values, not as fewer records.

# --- Step 3: Load ---
db_response = (
    supabase.table("weather_raw")
    .upsert(records, on_conflict="date")
    .execute()
)
print(f"Upserted {len(db_response.data)} rows into weather_raw")

# Idempotency:
# I ran the script a second time and the row count in weather_raw did not change
# (366 both times; the table has one extra row from insert_test_record in
# warmup_09.py, dated 2026-12-01). This shows the load step is idempotent: upsert
# with on_conflict="date" updates existing rows in place instead of inserting
# duplicates or raising an error, so running the script multiple times produces
# the same result as running it once.

# --- Step 4: Verify ---

# Total number of rows
count_response = supabase.table("weather_raw").select("date", count="exact").execute()
print(f"Total rows in weather_raw: {count_response.count}")

# Earliest and latest dates
all_dates = [row["date"] for row in supabase.table("weather_raw").select("date").execute().data]
print(f"Earliest date: {min(all_dates)}")
print(f"Latest date:   {max(all_dates)}")

# Row for 2023-07-04 (or the nearest date if it is missing)
target = "2023-07-04"
row = supabase.table("weather_raw").select("*").eq("date", target).execute().data
if not row:
    target_date = date.fromisoformat(target)
    nearest = min(all_dates, key=lambda d: abs(date.fromisoformat(d) - target_date))
    print(f"{target} is missing; using the nearest date, {nearest}")
    row = supabase.table("weather_raw").select("*").eq("date", nearest).execute().data
print("Row:", row)