# Benchmark

Simulated 100 kWp plants, 20 per climate, one string fault and four washes each.
Seeds 100-119; the method was tuned on seeds 0-19.

| Climate | True dust loss | Error (this tool) | Bias | Error (naive) | Range holds truth | Faults found | False faults |
|---|---|---|---|---|---|---|---|
| gulf-desert | 12.2% | 0.62 pts | +0.56 pts | 1.79 pts | 55% | 18/20 | 1 |
| bekaa-valley | 4.6% | 0.62 pts | +0.57 pts | 2.99 pts | 60% | 17/20 | 1 |

Yearly cost of dust + washing (price 0.10/kWh, 60 per wash), on 100 unseen years:

| Policy | gulf-desert | bekaa-valley |
|---|---|---|
| never wash | 5626 (0.0 washes) | 1686 (0.0 washes) |
| every 30 days | 1708 (12.0 washes) | 1115 (12.0 washes) |
| best calendar, chosen in hindsight | 1708 (12.0 washes) | 1021 (7.0 washes) |
| planner | 1404 (11.8 washes) | 681 (5.3 washes) |

