# pv-soiling-planner

[![CI](https://github.com/mhammaddiranyeng-cell/pv-soiling-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/mhammaddiranyeng-cell/pv-soiling-planner/actions/workflows/ci.yml)

**How much is dust costing this solar plant, and is it worth washing today?**

In dusty regions such as the Gulf and the Bekaa valley, panels lose output every day until rain or a crew cleans them. Washing too often wastes money and water. Washing too late wastes energy. The logs hold the answer, but a dead string looks just like dust, and washing does not fix a dead string.

This tool reads the hourly inverter log and:

1. measures the energy lost to **dust**, separately from **dead strings**,
2. names each jump in the data: rain, wash, dust storm, string fault, repair,
3. says **at what dust level a wash pays for itself**, month by month, and whether to wash today or wait for forecast rain.

It needs only NumPy and runs offline. A plant simulator is included, so you can try it without any data.

![Daily output, fitted dust sawtooth and dead strings](docs/chart.svg)

*Simulated plant. The orange area is two dead strings. No wash brings that back.*

## Quick start

```bash
git clone https://github.com/mhammaddiranyeng-cell/pv-soiling-planner
cd pv-soiling-planner
pip install -r requirements.txt
python -m pv_soiling demo
```

This simulates a year, analyses it, and writes `out/report.md` and `out/chart.svg` ([sample report](docs/sample-report.md)):

```text
- Dust loss: 8.8% of clean output, 16,763 kWh, worth 1,676 (rough range 7.8% to 9.0%)
- Dead strings: 1.3%, 2,563 kWh. Washing does not bring this back.
- Dust on the panels now: 1.4%
- Decision for 2025-12-31: WAIT. Washing now would cost 40 more than waiting

Simulated truth: dust loss 8.6%
```

With your own log:

```bash
python -m pv_soiling analyze plant.csv --kwp 100 --ac-limit 85 --strings 10 \
    --cleaned 2025-04-01 2025-06-30 --price 0.10 --wash-cost 60 --rain 0.7 0.2
```

`--rain` is the chance of a cleaning rain tonight and on the following nights. The CSV has one row per hour:

| Column | Meaning |
|---|---|
| `timestamp` | `2025-01-01T10`, local time |
| `poa_wm2` | irradiance in the plane of the panels |
| `temp_air_c` | air temperature |
| `power_kw` | AC power |
| `rain_mm` | optional, but it makes the event names much better |

## How it works

```mermaid
flowchart LR
    A[Hourly log] --> B[Daily index<br/>measured / expected]
    B --> C[Sawtooth fit<br/>exact changepoint search]
    C --> D[Explain the jumps<br/>Viterbi]
    D --> E[Dust loss and<br/>dead strings in kWh]
    D --> F[Monthly dust rate,<br/>rain, storms]
    F --> G[Wash threshold<br/>dynamic programming]
    G --> H[Wash today or wait]
```

- **Daily index.** Power is divided by what a clean plant would give at that irradiance and temperature. Hours where the inverter clips are left out, because clipping hides dust.
- **Sawtooth fit.** Dust only builds up between cleanings, so the index is a set of falling lines separated by jumps. Dynamic programming finds the best set of break points for the whole year, not a local optimum.
- **Dust or dead string?** One jump cannot tell: a storm and a dead string can both cost 10%. The rest of the year can. *Water removes dust but cannot revive a string*, and dead strings come in whole numbers. A Viterbi search picks the cheapest explanation for all jumps together.
- **When to wash.** A stochastic dynamic programme weighs the price of a wash against the energy lost while waiting, including the chance that rain does the job for free. With no rain and constant dust it gives the textbook interval √(2C / daily loss growth), which is one of the tests.

## Results

`python -m pv_soiling benchmark` on 20 simulated 100 kWp plants per climate. The method was tuned on other random seeds. "Naive" means calling everything below the plant's best days dust.

| Climate | True dust loss | Error (this tool) | Error (naive) | String faults found | False faults |
|---|---|---|---|---|---|
| gulf-desert | 12.2% | **0.62 pts** | 1.79 pts | 18 / 20 | 1 |
| bekaa-valley | 4.6% | **0.62 pts** | 2.99 pts | 17 / 20 | 1 |

Yearly cost of lost energy plus washing, at 0.10 per kWh and 60 per wash. Each plan is made from one year of data and then used on 10 years it has not seen, for 10 plants per climate:

| Policy | gulf-desert | bekaa-valley |
|---|---|---|
| never wash | 5626 | 1686 |
| every 30 days | 1708 | 1115 |
| best fixed calendar, chosen in hindsight | 1708 | 1021 |
| **planner** | **1404** | **681** |

Full output: [docs/benchmark.md](docs/benchmark.md).

## Limits

- **All results are from simulation.** The two climates use plausible numbers, not measurements from real sites. The simulator and the analysis share some assumptions (for example, storms rarely cost more than 15%), so expect larger errors on real data.
- **The dust estimate is about 0.6 points too high on average**, probably because the cleanest-looking days are partly luck.
- **The range in the report is too narrow.** It is built as a 90% interval but held the truth for only 55–60% of the test plants. Treat it as a rough guide.
- **The irradiance sensor must be kept clean.** A sensor as dusty as the panels hides the loss.
- A fault that starts just before a rain and is the size of a small storm can be taken for dust. When a drop matches dead strings and nothing has been cleaned since, the report asks you to check string currents before paying for a wash.
- In the policy test the operator knows the dust level to within about 1 point. The planner also ignores inverter clipping, so on heavily oversized arrays it washes a little early.
- Slow panel ageing (about 0.5% per year) is not modelled. Analyse one year at a time.

For multi-year studies on real fleets, look at NREL's [RdTools](https://github.com/NREL/rdtools), whose stochastic rate and recovery method is the established way to measure soiling. This project adds the split between dust and dead strings, and the wash decision.

## Tests

```bash
pytest -q
```

35 tests: the segmentation is checked against brute force, the planner against a hand calculation and the textbook formula, and accuracy on plants not used for tuning.

## Tech

Python · NumPy · changepoint detection · Viterbi · stochastic dynamic programming · bootstrap · pytest · GitHub Actions
