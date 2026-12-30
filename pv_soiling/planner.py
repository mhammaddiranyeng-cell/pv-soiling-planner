"""When is a wash worth its price? Stochastic dynamic programming over dust level."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analyze import Analysis
from .data import PlantLog

STEP = 0.0025
GRID = np.arange(0, 0.6 + STEP / 2, STEP)  # dust loss, 0 = clean
FULL_RAIN_MM = 3.0


@dataclass(frozen=True)
class SiteModel:
    """What the planner needs, one value per calendar month."""

    rate: np.ndarray  # dust loss gained per day
    rain: np.ndarray  # probability per day of a rain that cleans
    energy: np.ndarray  # kWh per day of the clean plant
    storm_prob: float = 0.0
    storm_size: float = 0.0


def learn_site(log: PlantLog, result: Analysis) -> SiteModel:
    """Turn one analysed log into monthly dust, rain and energy figures."""
    months = log.months
    slope = np.zeros(log.n_days)
    for i, seg in enumerate(result.segments):
        end = log.n_days if i == len(result.segments) - 1 else result.segments[i + 1].first
        slope[(0 if i == 0 else seg.first):end] = -seg.slope
    rate = slope / (result.baseline * result.strings)
    wet = log.rain.reshape(-1, 24).sum(axis=1) >= FULL_RAIN_MM

    def monthly(values: np.ndarray, prior: float) -> np.ndarray:
        """Monthly mean pulled towards the year's mean when a month has few days."""
        count = np.bincount(months, minlength=12)
        return (np.bincount(months, values, minlength=12) + prior * values.mean()) / (count + prior)

    storms = [-e.change for e in result.events if e.kind == "dust-storm"]
    return SiteModel(
        rate=monthly(rate, 5.0),
        rain=monthly(wet.astype(float), 2.0),
        energy=monthly(result.clean_daily_kwh, 0.01),
        storm_prob=len(storms) / log.n_days,
        storm_size=float(np.mean(storms)) if storms else 0.0,
    )


@dataclass
class Plan:
    threshold: np.ndarray  # wash when dust loss reaches this, per day of year (inf = never)
    value: np.ndarray  # expected cost to go, [day, dust level]
    site: SiteModel
    price: float
    wash_cost: float


def _month_of_day(day: int) -> int:
    return int((np.datetime64("2025-01-01") + day % 365).astype("datetime64[M]").astype(int) % 12)


MONTH = np.array([_month_of_day(d) for d in range(365)])


def _day_ahead(site: SiteModel, after: np.ndarray, month: int, rain_prob: float) -> np.ndarray:
    """Expected cost-to-go tomorrow for each dust level tonight."""
    grown = GRID + site.rate[month]
    calm = np.interp(grown, GRID, after)
    storm = np.interp(grown + site.storm_size, GRID, after)
    dry = (1 - site.storm_prob) * calm + site.storm_prob * storm
    return rain_prob * after[0] + (1 - rain_prob) * dry


def optimise(site: SiteModel, price: float, wash_cost: float, years: int = 4) -> Plan:
    """Backward induction. Later years only remove the end-of-horizon effect."""
    if price <= 0 or wash_cost <= 0:
        raise ValueError("price and wash_cost must be positive")
    after = np.zeros(len(GRID))
    value, threshold = np.empty((366, len(GRID))), np.empty(365)
    for t in range(365 * years - 1, -1, -1):
        m = MONTH[t % 365]
        wait = price * site.energy[m] * GRID + _day_ahead(site, after, m, site.rain[m])
        wash = wash_cost + wait[0]
        if t < 365:
            if t == 364:
                value[365] = after
            worth = np.flatnonzero(wait > wash)
            threshold[t] = GRID[worth[0]] if len(worth) else np.inf
        after = np.minimum(wait, wash)
        if t < 365:
            value[t] = after
    return Plan(threshold, value, site, price, wash_cost)


@dataclass(frozen=True)
class Advice:
    wash: bool
    saving: float  # expected money saved by washing today instead of deciding tomorrow
    threshold: float


def advise(plan: Plan, day_of_year: int, dust_loss: float, rain_forecast=()) -> Advice:
    """Wash today or wait? `rain_forecast` holds the chance of a cleaning rain
    for tonight and the following nights; it replaces the climate average."""
    if any(not 0 <= p <= 1 for p in rain_forecast):
        raise ValueError("rain probabilities must be between 0 and 1")
    today, site = day_of_year % 365, plan.site
    horizon = max(len(rain_forecast), 1)
    after = plan.value[(today + horizon - 1) % 365 + 1]
    wait = after
    for k in range(horizon - 1, -1, -1):
        m = MONTH[(today + k) % 365]
        chance = rain_forecast[k] if k < len(rain_forecast) else site.rain[m]
        wait = plan.price * site.energy[m] * GRID + _day_ahead(site, after, m, chance)
        after = np.minimum(wait, plan.wash_cost + wait[0])
    saving = float(np.interp(dust_loss, GRID, wait) - plan.wash_cost - wait[0])
    worth = np.flatnonzero(wait > plan.wash_cost + wait[0])
    return Advice(saving > 0, saving, float(GRID[worth[0]]) if len(worth) else float("inf"))


def fixed_calendar(interval: int | None) -> np.ndarray:
    """Threshold vector that washes every `interval` days whatever the dust level."""
    out = np.full(365, np.inf)
    if interval:
        out[interval - 1::interval] = 0.0
    return out


def expected_cost(
    site: SiteModel, threshold: np.ndarray, price: float, wash_cost: float, years: int = 3
) -> tuple[float, float]:
    """Expected (cost, washes) per year starting clean, by moving the whole
    probability distribution of dust forward. No random sampling involved."""
    p = np.zeros(len(GRID))
    p[0] = 1.0
    cost = washes = 0.0
    for t in range(365 * years):
        m = MONTH[t % 365]
        hit = GRID >= threshold[t % 365] - 1e-12
        share = float(p[hit].sum())
        if share:
            p = np.where(hit, 0.0, p)
            p[0] += share
        washes += share
        cost += share * wash_cost + price * site.energy[m] * float(p @ GRID)
        nxt = np.zeros_like(p)
        for weight, growth in ((1 - site.storm_prob, site.rate[m]),
                               (site.storm_prob, site.rate[m] + site.storm_size)):
            position = np.minimum((GRID + growth) / STEP, len(GRID) - 1)
            low = np.minimum(position.astype(int), len(GRID) - 2)
            frac = position - low
            nxt += np.bincount(low, weight * p * (1 - frac), len(GRID))
            nxt += np.bincount(low + 1, weight * p * frac, len(GRID))
        p = nxt * (1 - site.rain[m])
        p[0] += site.rain[m]
    return cost / years, washes / years
