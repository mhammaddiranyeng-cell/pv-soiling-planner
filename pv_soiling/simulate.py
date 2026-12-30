"""Synthetic PV plant with known dust, rain, storms, washes and string faults.

The climate numbers are illustrative, chosen to be plausible. They are not
measurements of any real site.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import Plant, PlantLog

FULL_CLEAN_MM = 3.0


@dataclass(frozen=True)
class Climate:
    latitude: float
    temp_mean: float
    temp_swing: float
    rate: tuple[float, ...]  # mean dust loss per day, by month
    storm: tuple[float, ...]  # dust storm probability per day
    rain: tuple[float, ...]  # rain probability per day
    cloud: tuple[float, ...]  # probability of a cloudy day


CLIMATES = {
    "gulf-desert": Climate(
        24.7, 27.0, 10.0,
        rate=(.0020, .0024, .0034, .0040, .0044, .0042, .0040, .0036, .0030, .0026, .0022, .0020),
        storm=(.005, .01, .025, .03, .03, .015, .01, .01, .005, .005, .005, .005),
        rain=(.06, .05, .07, .07, .02, 0, 0, 0, 0, .01, .04, .06),
        cloud=(.25, .2, .25, .25, .1, .03, .03, .03, .03, .08, .2, .25),
    ),
    "bekaa-valley": Climate(
        33.8, 16.0, 10.0,
        rate=(.0006, .0007, .0010, .0014, .0020, .0026, .0030, .0032, .0028, .0018, .0010, .0007),
        storm=(0, .004, .01, .01, .008, .002, 0, 0, .004, .006, .003, 0),
        rain=(.40, .38, .28, .16, .08, .01, 0, 0, .02, .12, .22, .35),
        cloud=(.55, .5, .4, .3, .15, .05, .03, .03, .08, .25, .4, .5),
    ),
}


@dataclass
class Truth:
    """What really happened, day by day. The analysis never sees this."""

    soiling: np.ndarray  # 1 = clean
    strings: np.ndarray  # share of strings alive
    system: float
    dust_rate: np.ndarray
    storms: list[int] = field(default_factory=list)
    faults: list[tuple[int, int, int]] = field(default_factory=list)  # start, end, strings


def dust_year(climate: Climate, months: np.ndarray, rng: np.random.Generator):
    """Random daily dust gain, storm loss and rain for the given days."""
    n = len(months)
    gain = np.array(climate.rate)[months] * rng.lognormal(-0.08, 0.4, n)
    storms = np.where(rng.random(n) < np.array(climate.storm)[months], rng.uniform(.03, .13, n), 0.0)
    rain = np.where(rng.random(n) < np.array(climate.rain)[months], rng.exponential(6.0, n), 0.0)
    return gain, storms, rain


def rain_effect(rain_mm: float, loss: float) -> float:
    """Dust loss left after rain: heavy rain cleans, light rain only helps."""
    if rain_mm >= FULL_CLEAN_MM:
        return 0.03 * loss
    if rain_mm >= 0.5:
        return 0.6 * loss
    return loss


def simulate(
    climate: str = "gulf-desert",
    days: int = 365,
    seed: int = 0,
    plant: Plant = Plant(),
    wash_every: int | None = 90,
    faults: int = 1,
    start: str = "2025-01-01",
) -> tuple[PlantLog, Truth]:
    """Simulate an hourly log and the truth behind it."""
    if climate not in CLIMATES:
        raise ValueError(f"unknown climate {climate!r}, choose from {sorted(CLIMATES)}")
    c = CLIMATES[climate]
    rng = np.random.default_rng(seed)
    first = np.datetime64(start, "D")
    dates = first + np.arange(days)
    months = dates.astype("datetime64[M]").astype(int) % 12
    doy = (dates - dates.astype("datetime64[Y]")).astype(int) + 1

    gain, storm, rain = dust_year(c, months, rng)
    wash_days = list(range(wash_every, days, wash_every)) if wash_every else []

    loss, soiling = 0.0, np.empty(days)
    for d in range(days):
        loss = min(rain_effect(rain[d], loss + gain[d] + storm[d]), 0.6)
        if d in wash_days:
            loss = 0.0
        soiling[d] = 1.0 - loss

    strings, fault_list = np.ones(days), []
    for i in range(faults):
        span = days // faults
        length = int(rng.integers(20, 60))
        begin = int(rng.integers(i * span + 10, max(i * span + 11, (i + 1) * span - length - 5)))
        dead = int(rng.integers(1, 3)) if plant.n_strings >= 5 else 1
        strings[begin:begin + length] = 1 - dead / plant.n_strings
        fault_list.append((begin, min(begin + length, days), dead))

    # Sun position for a south-facing array tilted at the latitude.
    hour = np.arange(24) + 0.5
    angle = np.radians(15 * (hour - 12))
    decl = np.radians(23.45 * np.sin(2 * np.pi * (284 + doy) / 365))[:, None]
    lat = np.radians(c.latitude)
    elevation = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(angle)
    facing = np.clip(np.cos(decl) * np.cos(angle), 0, None)
    clear = np.where(elevation > 0, 1040 * facing**1.15, 0.0)
    cloudy = (rng.random(days) < np.array(c.cloud)[months]) | (rain > 0)
    sky = np.where(cloudy, rng.uniform(.25, .8, days), rng.uniform(.93, 1, days))[:, None]
    jitter = rng.normal(0, np.where(cloudy, .15, .01)[:, None], (days, 24))
    poa = clear * np.clip(sky * (1 + jitter), .05, 1.05)
    season = c.temp_mean - c.temp_swing * np.cos(2 * np.pi * (doy - 20) / 365)
    temp = season[:, None] + 5 * np.cos(np.radians(15 * (hour - 15))) + rng.normal(0, 1.5, (days, 1))

    system = float(rng.uniform(.9, .97))
    daily_error = rng.normal(1, np.where(cloudy, .014, .007))[:, None]
    dc = plant.expected_dc(poa, temp) * system * (soiling * strings)[:, None]
    power = np.minimum(dc * daily_error * rng.normal(1, .015, dc.shape), plant.ac_limit_kw)
    for d in rng.choice(days, size=days // 60, replace=False):  # grid outages
        power[d, int(rng.integers(8, 12)):int(rng.integers(13, 18))] = 0.0

    rain_hourly = np.zeros((days, 24))
    rain_hourly[:, 3] = rain
    log = PlantLog(first, poa.ravel(), temp.ravel(), power.ravel(), rain_hourly.ravel(),
                   [dates[d] for d in wash_days])
    truth = Truth(soiling, strings, system, gain, list(np.flatnonzero(storm)), fault_list)
    return log, truth
