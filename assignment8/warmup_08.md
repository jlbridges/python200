My Supabase project is set up, and I did not run into any issues.

## Cloud Cost Analysis

**Scenario A (t3.micro, 160 hours/month, US East):** about $1.66 per month. The t3.micro on-demand rate is $0.0104 per hour, and 160 × $0.0104 = $1.664.

**Scenario B (US East):** about $2,387 per month.
- p3.2xlarge, 730 hours at $3.06 per hour: $2,233.80
- RDS db.m5.large (PostgreSQL, single-AZ): about $130
- S3 Standard, 1 TB at $0.023 per GB: about $23.55

The p3.2xlarge accounts for about 94% of Scenario B's total. [WRITE YOUR OWN REACTION: whether the numbers surprised you.]

**Comparison:** Scenario B costs about 1,400 times as much as Scenario A, and the GPU instance alone is most of that difference. Leaving a GPU instance running 24/7 is expensive, so a GPU is worth it only for work that needs one, and only while it is running. The intro lesson makes the same point: rent a GPU for an afternoon and shut it down, because forgetting to turn it off can generate surprising bills. If the data fits on one machine and the compute demands are small, local processing is often faster and cheaper.