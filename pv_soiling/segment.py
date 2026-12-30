"""Exact changepoint search for a sawtooth: falling lines separated by jumps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    first: int  # first and last day covered
    last: int
    level: float  # fitted value on the first day
    slope: float  # per day, never positive

    def at(self, day: float) -> float:
        return self.level + self.slope * (day - self.first)


def noise_sigma(y: np.ndarray) -> float:
    """Day-to-day noise from first differences, so slow trends and rare jumps cancel."""
    if len(y) < 3:
        return 1e-4
    diff = np.diff(y)
    return max(1.4826 * float(np.median(np.abs(diff - np.median(diff)))) / np.sqrt(2), 1e-4)


def drop_outliers(y: np.ndarray, sigma: float, k: float = 4.0) -> np.ndarray:
    """Mask of days to keep: a day far from both neighbours' median is a glitch."""
    padded = np.pad(y, 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 5)
    return np.abs(y - np.median(windows, axis=1)) < k * sigma


def fit_sawtooth(
    days: np.ndarray, y: np.ndarray, sigma: float, penalty: float = 4.0, min_len: int = 4
) -> list[Segment]:
    """Minimise squared error + penalty * sigma^2 * log(n) per segment.

    Dust only builds up between cleanings, so a segment that would slope upwards
    is fitted flat. Dynamic programming over all start points gives the global
    optimum in O(n^2).
    """
    n = len(y)
    if n < min_len:
        raise ValueError(f"need at least {min_len} usable days, got {n}")
    x = days.astype(float)
    centre = y.mean()
    v = y - centre

    def prefix(a: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(a)])

    sx, sy, sxx, sxy, syy = (prefix(a) for a in (x, v, x * x, x * v, v * v))

    def stats(i, j):
        m = j - i
        mx, my = (sx[j] - sx[i]) / m, (sy[j] - sy[i]) / m
        cxx = sxx[j] - sxx[i] - m * mx * mx
        cxy = sxy[j] - sxy[i] - m * mx * my
        cyy = syy[j] - syy[i] - m * my * my
        slope = np.minimum(cxy / np.maximum(cxx, 1e-12), 0.0)
        return mx, my, slope, cyy - slope * cxy

    per_segment = penalty * sigma**2 * np.log(max(n, 2))
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    back = np.zeros(n + 1, dtype=int)
    for j in range(min_len, n + 1):
        starts = np.arange(0, j - min_len + 1)
        cost = best[starts] + stats(starts, j)[3] + per_segment
        k = int(np.argmin(cost))
        best[j], back[j] = cost[k], k

    segments, j = [], n
    while j > 0:
        i = int(back[j])
        mx, my, slope, _ = stats(i, j)
        level = my + centre + slope * (x[i] - mx)
        segments.append(Segment(int(days[i]), int(days[j - 1]), float(level), float(slope)))
        j = i
    return segments[::-1]
