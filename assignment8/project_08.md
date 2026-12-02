# Project 08: Supabase Setup and Cloud Cost Analysis

## Part A: Supabase Setup
My Supabase project (python200) is set up. Both tables, weather_raw and
weather_enriched, exist with the correct columns, and Row Level Security is
disabled on both. I ran into no issues.

## Part B: Cloud Cost Analysis
Scenario A (t3.micro, ~160 hours/month, On-Demand): $1.66/month.

Scenario B (p3.2xlarge 24/7 at $2,233.80, RDS db.m5.large at $181.59,
S3 Standard 1 TB at $23.55): about $2,438.94/month.

The prices surprised me. I knew a GPU instance would cost more, but I didn't
expect the p3.2xlarge alone to be over 90% of the Scenario B bill, or for
1 TB of S3 storage to cost only about $23 a month. Scenario A was so cheap
it was almost nothing.

Scenario B costs over a thousand times more than Scenario A. A GPU instance is
worth it for work that needs it, like model training or heavy parallel
computation, especially if it can be shut down when the job finishes. Running
one 24/7 for light work wastes money.

## Video
https://youtu.be/dgtCevSHwYg