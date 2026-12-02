# --- Supabase Connection ---

import os
from dotenv import load_dotenv
from supabase import create_client

# Q1
"""
supabase-py needs two pieces of information:
1. The project URL, in the form https://<project-id>.supabase.co.
2. The API key (the anon key).

Both are in the Supabase dashboard: click the gear icon (Project Settings) in the
left sidebar, then API. The URL is under "Project URL" and the keys are under
"Project API keys".

They should never be hardcoded in a Python script because a key committed to a
public GitHub repository can be scraped by automated bots within minutes. Instead
they are stored in a .env file that is listed in .gitignore, so the file stays on
my local machine.
"""


# Q2
def get_client():
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    missing = [name for name, value in (("SUPABASE_URL", url), ("SUPABASE_KEY", key)) if not value]
    if missing:
        raise ValueError(
            f"Missing environment variable(s): {', '.join(missing)}. "
            "Check that your .env file exists in the directory where the script is run "
            "and that the variable names are spelled exactly right."
        )

    return create_client(url, key)


# Q3
"""
Row Level Security (RLS) lets you define fine-grained access policies on a table,
for example "a user can only read their own rows." Supabase enables it on new
tables by default.

I disabled it on my tables for this course so my scripts can read and write
freely without my having to configure access policies. It is an important
production feature, but it adds complexity during development.

I would keep it enabled in a real application with many users, where each user's
data must be private (for example, an app where every user can see only their own
records).
"""


# --- supabase-py CRUD ---

from datetime import date


# CRUD Q1
def insert_test_record(supabase):
    record = {
        "date":               date.today().isoformat(),
        "temperature_2m_max": 8.5,
        "temperature_2m_min": 1.2,
        "precipitation_sum":  0.0,
        "wind_speed_10m_max": 14.3,
    }
    response = supabase.table("weather_raw").insert(record).execute()
    print(response.data)
    return response


"""
If I ran insert_test_record twice, the second run would raise an error, because
date is the primary key of weather_raw and a row with today's date already
exists. To make it safe to run multiple times, I would replace .insert(record)
with .upsert(record, on_conflict="date"), which inserts the row if the date is
new and updates the existing row if it is not.
"""


# CRUD Q2
def get_records_by_date_range(supabase, start, end):
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .execute()
    )
    return response.data


# CRUD Q3
"""
insert adds new rows and raises an error if a row with the same primary key
already exists. upsert inserts a row if its key is new and updates the existing
row if the key already exists (on_conflict tells Supabase which column to check).

I would choose insert when a duplicate would indicate a bug and I want the
database to tell me, for example logging a one-time event where every row should
be new. I would choose upsert for a pipeline load step that may run more than
once on the same data, such as reloading a year of weather data into weather_raw.
"""


def safe_upsert(supabase, records):
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_raw")
    return response


# --- Idempotency ---

# Idempotency Q1
"""
Idempotency means running an operation multiple times produces the same result as
running it once. It matters for a data pipeline because pipelines are often
re-run: after a failure, on a schedule, or by accident. If a re-run changes the
result, the data cannot be trusted.

Example of what goes wrong without it: a pipeline uses plain insert to load 365
rows into weather_raw and crashes after loading 200. When I restart it, it tries
to insert the first row again, and because that date already exists, the database
raises a primary key error. The load can never finish unless I manually delete
the 200 partial rows first. With upsert, the restart would update the 200 existing
rows in place and insert the remaining 165, leaving exactly 365 rows.
"""


if __name__ == "__main__":
    supabase = get_client()

    # CRUD Q1: already run once, which inserted today's test row. Running it again
    # would raise the duplicate-date error described above, so it is commented out.
    # insert_test_record(supabase)

    # CRUD Q2: the range includes the row inserted in Q1
    today = date.today().isoformat()
    print(get_records_by_date_range(supabase, "2026-01-01", today))