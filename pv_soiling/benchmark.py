"""Score the analysis and the planner against simulated truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analyze import analyze, daily_index, energy
from .data import Plant
from .planner import MONTH, Plan, fixed_calendar, learn_site, optimise
from .simulate import CLIMATES, dust_year, rain_effect, simulate


@dataclass
class LossScore:
    climate: str
    true_loss: float  # mean over plants
    error: float  # mean absolute error, share of clean energy
    bias: float
    naive_error: float
    covered: float  # share of plants whose rough range holds the truth
    faults_found: int
    faults: int
    false_faults: int


def naive_loss(index: np.ndarray) -> float:
    """Common shortcut: everything below the plant's best days is called dust."""
    good = index[np.isfinite(index)]
    return float(1 - np.mean(np.minimum(good / np.quantile(good, 0.95), 1.0)))


def score_losses(climate: str, plants: int = 20, bootstrap: int = 40, first_seed: int = 0) -> LossScore:
    plant = Plant()
    errors, naive, truths, covered = [], [], [], []
    found = total = false = 0
    for seed in range(first_seed, first_seed + plants):
        log, truth = simulate(climate, seed=seed, plant=plant)
        result = analyze(log, plant, bootstrap=bootstrap, seed=seed)
        clean, dust, _ = energy(log, plant, truth.system, truth.soiling, truth.strings)
        real = dust / clean.sum()
        truths.append(real)
        errors.append(result.soiling_loss - real)
        naive.append(naive_loss(daily_index(log, plant)) - real)
        if result.interval:
            covered.append(result.interval[0] <= real <= result.interval[1])
        reported = [(e.day, int(e.note.split()[0])) for e in result.events if e.kind == "string-fault"]
        hits = {
            (day, count) for day, count in reported
            for begin, _, dead in truth.faults if abs(day - begin) <= 5 and count == dead
        }
        found, total = found + len(hits), total + len(truth.faults)
        false += len(reported) - len(hits)
    return LossScore(climate, float(np.mean(truths)), float(np.mean(np.abs(errors))),
                     float(np.mean(errors)), float(np.mean(np.abs(naive))),
                     float(np.mean(covered)) if covered else float("nan"), found, total, false)


def run_policy(threshold, gain, storms, rain, clean_kwh, price, wash_cost, noise) -> tuple[float, int]:
    """Cost of one simulated year. The operator sees the dust level with an error."""
    loss, cost, washes = 0.0, 0.0, 0
    for d in range(365):
        if loss + noise[d] >= threshold[d]:
            loss, washes, cost = 0.0, washes + 1, cost + wash_cost
        cost += price * clean_kwh[d] * loss
        loss = min(rain_effect(rain[d], loss + gain[d] + storms[d]), 0.6)
    return cost, washes


def score_policies(
    climate: str, price: float, wash_cost: float, plants: int = 10, years: int = 10,
    first_seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Plan from one analysed year, then live through other years it has not seen."""
    plant = Plant()
    calendars = {"never": None, **{f"every {d} days": d for d in range(10, 121, 10)}}
    totals: dict[str, list[tuple[float, int]]] = {k: [] for k in [*calendars, "planner"]}
    for seed in range(first_seed, first_seed + plants):
        log, _ = simulate(climate, seed=seed, plant=plant)
        result = analyze(log, plant)
        plan: Plan = optimise(learn_site(log, result), price, wash_cost)
        for year in range(years):
            rng = np.random.default_rng([seed, year, 7])
            gain, storms, rain = dust_year(CLIMATES[climate], MONTH, rng)
            noise = rng.normal(0, 0.01, 365)
            args = (gain, storms, rain, result.clean_daily_kwh, price, wash_cost)
            totals["planner"].append(run_policy(plan.threshold, *args, noise))
            for name, interval in calendars.items():
                # A calendar does not look at the dust, so sensor noise is irrelevant.
                calendar = np.where(np.isinf(fixed_calendar(interval)), np.inf, -np.inf)
                totals[name].append(run_policy(calendar, *args, np.zeros(365)))
    means = {k: tuple(float(x) for x in np.mean(v, axis=0)) for k, v in totals.items()}
    best = min((k for k in calendars if k != "never"), key=lambda k: means[k][0])
    return {"never wash": means["never"], "every 30 days": means["every 30 days"],
            "best calendar, chosen in hindsight": means[best], "planner": means["planner"]}


def report(plants: int = 20, first_seed: int = 100, price: float = 0.10, wash_cost: float = 60.0) -> str:
    lines = [
        "# Benchmark", "",
        f"Simulated 100 kWp plants, {plants} per climate, one string fault and four washes each.",
        f"Seeds {first_seed}-{first_seed + plants - 1}; the method was tuned on seeds 0-19.", "",
        "| Climate | True dust loss | Error (this tool) | Bias | Error (naive) | Range holds truth "
        "| Faults found | False faults |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for climate in CLIMATES:
        s = score_losses(climate, plants, first_seed=first_seed)
        lines.append(
            f"| {climate} | {s.true_loss:.1%} | {s.error * 100:.2f} pts | {s.bias * 100:+.2f} pts "
            f"| {s.naive_error * 100:.2f} pts | {s.covered:.0%} | {s.faults_found}/{s.faults} "
            f"| {s.false_faults} |"
        )
    lines += ["", f"Yearly cost of dust + washing (price {price:.2f}/kWh, {wash_cost:.0f} per wash), "
              "on 100 unseen years:", "", "| Policy | " + " | ".join(CLIMATES) + " |",
              "|---|" + "---|" * len(CLIMATES)]
    tables = [score_policies(c, price, wash_cost, first_seed=first_seed) for c in CLIMATES]
    for name in tables[0]:
        cells = [f"{t[name][0]:.0f} ({t[name][1]:.1f} washes)" for t in tables]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
