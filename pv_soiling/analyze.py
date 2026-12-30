"""From hourly logs to dust loss, separated from dead strings."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import Plant, PlantLog
from .segment import Segment, drop_outliers, fit_sawtooth, noise_sigma

MIN_POA = 400.0
MIN_JUMP = 0.018  # smaller steps are treated as a change of dust rate
CLEANING_RAIN_MM = 0.5

# Evidence needed to believe in an event, in units of log-likelihood.
FAULT_COST = 4.0
REPAIR_COST = 1.0
STORM_COST = 2.5
UNLOGGED_WASH_COST = 5.0


@dataclass(frozen=True)
class Event:
    day: int
    kind: str  # rain, wash, unlogged-wash, string-fault, repair, dust-storm
    change: float  # relative change in output, e.g. -0.10
    note: str = ""


@dataclass
class Analysis:
    soiling: np.ndarray  # daily soiling ratio, 1 = clean
    strings: np.ndarray  # estimated share of strings alive
    baseline: float  # output of the clean plant relative to nameplate
    index: np.ndarray  # daily measured performance index (NaN = unusable day)
    segments: list[Segment]
    events: list[Event]
    soiling_kwh: float
    fault_kwh: float
    clean_kwh: float
    clean_daily_kwh: np.ndarray
    interval: tuple[float, float] | None = None  # rough range of soiling_loss
    warnings: list[str] = field(default_factory=list)

    @property
    def soiling_loss(self) -> float:
        return self.soiling_kwh / self.clean_kwh

    @property
    def fault_loss(self) -> float:
        return self.fault_kwh / self.clean_kwh


def daily_index(log: PlantLog, plant: Plant) -> np.ndarray:
    """Measured / expected energy per day, on hours that carry information.

    Clipped hours are dropped because the inverter hides dust there. The filter
    uses *expected* power as well as measured power, so noise near the limit
    does not decide which hours are kept.
    """
    expected = plant.expected_dc(log.poa, log.temp_air)
    ok = (
        (log.poa >= MIN_POA)
        & (log.power > 0.05 * expected)
        & (log.power < 0.985 * plant.ac_limit_kw)
        & (expected < 1.0 * plant.ac_limit_kw)
        & np.isfinite(expected)
    )
    measured = np.where(ok, log.power, 0.0).reshape(-1, 24).sum(axis=1)
    reference = np.where(ok, expected, 0.0).reshape(-1, 24).sum(axis=1)
    enough = ok.reshape(-1, 24).sum(axis=1) >= 2
    return np.where(enough, measured / np.where(enough, reference, 1.0), np.nan)


def _explain(segments, baseline, rain, wash_days, n_strings):
    """Decide the number of dead strings per segment, for the whole year at once.

    One jump on its own is ambiguous: a storm and a dead string can both cost
    10 %. The rest of the year settles it, because water removes dust but cannot
    revive a string. So each possible history of dead strings gets a cost and the
    cheapest history wins (Viterbi). Costs are rough negative log-likelihoods.
    Returns (log string factor per segment, events).
    """
    start = np.log([max(s.level, 0.02) for s in segments])
    counts = np.arange(n_strings // 2 + 1 if n_strings > 1 else 1)
    factor = np.log1p(-counts / n_strings)
    clean = np.log(baseline)

    def quadratic(x, scale, cap):
        return np.minimum((x / scale) ** 2 / 2, cap)

    def above_clean(i):
        """Nothing can be cleaner than clean."""
        return quadratic(np.maximum(start[i] - clean - factor, 0.0), 0.012, 50.0)

    cost = np.where(counts == 0, 0.0, FAULT_COST) + above_clean(0)
    steps, history = [], []
    for i in range(1, len(segments)):
        before, after = segments[i - 1], segments[i]
        jump = start[i] - np.log(max(before.at(after.first), 0.02))
        window = range(before.last, after.first + 2)
        washed = any(d in wash_days for d in window)
        rain_mm = max((rain[d] for d in window if 0 <= d < len(rain)), default=0.0)
        # rest[k, m]: the part of the jump that going from k to m dead strings leaves over
        rest = jump - (factor[None, :] - factor[:, None])
        down = STORM_COST + 50 * np.maximum(-rest - 0.15, 0)  # very large storms are rare
        up = 0.0 if washed or rain_mm >= CLEANING_RAIN_MM else UNLOGGED_WASH_COST
        dust = np.where(rest < 0, quadratic(rest, 0.01, down), quadratic(rest, 0.01, up))
        change = counts[None, :] - counts[:, None]
        switch = np.where(change > 0, FAULT_COST, np.where(change < 0, REPAIR_COST, 0.0))
        # After water the plant should sit at the clean level of its living strings.
        trust = 8.0 if washed else 2.0 if rain_mm >= 3.0 else 0.0
        dirty = quadratic(np.minimum(start[i] - clean - factor, 0.0), 0.012, trust)
        total = cost[:, None] + dust + switch + dirty + above_clean(i)
        history.append(np.argmin(total, axis=0))
        cost = np.min(total, axis=0)
        steps.append((after.first, jump, washed, rain_mm >= CLEANING_RAIN_MM))

    state = [int(np.argmin(cost))]
    for previous in reversed(history):
        state.append(int(previous[state[-1]]))
    state.reverse()

    events = []
    if state[0]:
        events.append(Event(segments[0].first, "string-fault", float(np.expm1(factor[state[0]])),
                            f"{state[0]} of {n_strings} strings, from the start of the log"))
    for i, (day, jump, washed, rained) in enumerate(steps):
        old, new = state[i], state[i + 1]
        step = factor[new] - factor[old]
        if new > old:
            cleaned_later = any(
                (w or r) and state[j + 1] == new
                for j, (_, _, w, r) in enumerate(steps[i + 1:], i + 1)
                if all(state[m] == new for m in range(i + 1, j + 2))
            )
            repaired = any(s < new for s in state[i + 2:])
            note = ("later repaired" if repaired
                    else "survived a cleaning" if cleaned_later or washed else "not yet confirmed")
            events.append(Event(day, "string-fault", float(np.expm1(step)),
                                f"{new - old} of {n_strings} strings, {note}"))
        elif new < old:
            events.append(Event(day, "repair", float(np.expm1(step)), f"{old - new} strings back"))
        left = jump - step
        if left <= -MIN_JUMP:
            events.append(Event(day, "dust-storm", float(np.expm1(left))))
        elif left >= MIN_JUMP:
            kind = "wash" if washed else "rain" if rained else "unlogged-wash"
            events.append(Event(day, kind, float(np.expm1(left))))
    return factor[state], events


def _clean_level(segments: list[Segment], sigma: float) -> float:
    """Best estimate of the clean output from the highest segment starts.

    Taking the plain maximum would pick the luckiest noise, so all starts that
    are statistically tied with the best one are averaged.
    """
    level = np.array([s.level for s in segments])
    length = np.array([s.last - s.first + 1 for s in segments], dtype=float)
    error = 2 * sigma / np.sqrt(length)  # standard error of a line at its end point
    best = int(np.argmax(level - error))
    tied = level >= level[best] - 2 * error[best]
    return float(np.average(level[tied], weights=error[tied] ** -2))


def _solve(days, y, sigma, log, plant):
    segments = fit_sawtooth(days, y, sigma)
    baseline = _clean_level(segments, sigma)
    n = log.n_days
    rain = log.rain.reshape(-1, 24).sum(axis=1)
    wash = {int((d - log.start).astype(int)) for d in log.cleaned}
    factor, events = _explain(segments, baseline, rain, wash, plant.n_strings)

    fit, strings = np.empty(n), np.empty(n)
    for i, seg in enumerate(segments):
        begin = 0 if i == 0 else seg.first
        end = n if i == len(segments) - 1 else segments[i + 1].first
        fit[begin:end] = np.maximum(seg.at(np.arange(begin, end)), 0.02)
        strings[begin:end] = np.exp(factor[i])
    soiling = np.minimum(fit / (baseline * strings), 1.0)
    return segments, events, baseline, soiling, strings, fit


def energy(log: PlantLog, plant: Plant, system: float, soiling: np.ndarray, strings: np.ndarray):
    """Clean kWh per day plus kWh lost to dust and to dead strings.

    Losses are computed after the inverter limit: dust on a clipping plant is
    partly free, and counting it would oversell washing.
    """
    clean = np.nan_to_num(plant.expected_dc(log.poa, log.temp_air)).reshape(-1, 24) * system
    limit = plant.ac_limit_kw
    healthy = np.minimum(clean, limit)
    faulty = np.minimum(clean * strings[:, None], limit)
    actual = np.minimum(clean * (strings * soiling)[:, None], limit)
    return healthy.sum(axis=1), float((faulty - actual).sum()), float((healthy - faulty).sum())


def analyze(log: PlantLog, plant: Plant, bootstrap: int = 0, seed: int = 0) -> Analysis:
    """Estimate dust loss. `bootstrap` > 0 adds a rough range.

    The range is a nominal 90 % bootstrap interval. It is too narrow in practice:
    see the measured coverage in the benchmark before relying on it.
    """
    index = daily_index(log, plant)
    days = np.flatnonzero(np.isfinite(index) & (index > 0))
    if len(days) < 30:
        raise ValueError(f"only {len(days)} usable days, need at least 30")
    y = index[days]
    sigma = noise_sigma(y)
    keep = drop_outliers(y, sigma)
    days, y = days[keep], y[keep]
    segments, events, system, soiling, strings, fit = _solve(days, y, sigma, log, plant)
    daily, dust, fault = energy(log, plant, system, soiling, strings)

    warnings = []
    if not any(e.kind in ("rain", "wash", "unlogged-wash") for e in events):
        warnings.append(
            "No cleaning seen, so the clean level is unknown: the dust loss is a lower bound."
        )
    if any("not yet confirmed" in e.note for e in events):
        warnings.append(
            "A drop matches dead strings but nothing has been cleaned since. "
            "Check string currents before paying for a wash."
        )
    result = Analysis(soiling, strings, system, index, segments, events, dust, fault,
                      float(daily.sum()), daily, warnings=warnings)
    if bootstrap:
        rng = np.random.default_rng(seed)
        residual, block = y - fit[days], 5
        losses = []
        for _ in range(bootstrap):
            picks = rng.integers(0, len(y) - block + 1, len(y) // block + 1)
            noise = np.concatenate([residual[p:p + block] for p in picks])[: len(y)]
            _, _, s, soil, alive, _ = _solve(days, fit[days] + noise, sigma, log, plant)
            d, lost, _ = energy(log, plant, s, soil, alive)
            losses.append(lost / d.sum())
        # Picking the best-looking days as "clean" biases the loss upwards, and each
        # resample repeats that bias. Mirroring the quantiles around the estimate
        # (basic bootstrap) removes it; the plain percentiles would double it.
        low, high = 2 * result.soiling_loss - np.quantile(losses, [0.95, 0.05])
        result.interval = (max(float(low), 0.0), max(float(high), 0.0))
    return result
