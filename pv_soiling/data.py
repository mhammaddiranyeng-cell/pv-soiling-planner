"""Plant description, hourly log container and CSV input/output."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

COLUMNS = ("timestamp", "poa_wm2", "temp_air_c", "power_kw", "rain_mm")


@dataclass(frozen=True)
class Plant:
    """Nameplate data. Everything here is printed on the inverter or the invoice."""

    kwp: float = 100.0
    ac_limit_kw: float = 85.0
    n_strings: int = 10
    temp_coeff: float = -0.0037  # power change per deg C above 25
    cell_rise: float = 0.03  # deg C above ambient per W/m2

    def __post_init__(self) -> None:
        if self.kwp <= 0 or self.ac_limit_kw <= 0:
            raise ValueError("kwp and ac_limit_kw must be positive")
        if self.n_strings < 1:
            raise ValueError("n_strings must be at least 1")

    def expected_dc(self, poa: np.ndarray, temp_air: np.ndarray) -> np.ndarray:
        """Power of a clean, healthy array before inverter clipping."""
        cell = temp_air + self.cell_rise * poa
        return self.kwp * poa / 1000.0 * (1.0 + self.temp_coeff * (cell - 25.0))


@dataclass
class PlantLog:
    """Hourly measurements for whole days: every array has 24 * n_days values."""

    start: np.datetime64
    poa: np.ndarray
    temp_air: np.ndarray
    power: np.ndarray
    rain: np.ndarray
    cleaned: list[np.datetime64] = field(default_factory=list)

    @property
    def n_days(self) -> int:
        return len(self.poa) // 24

    @property
    def dates(self) -> np.ndarray:
        return self.start + np.arange(self.n_days)

    @property
    def months(self) -> np.ndarray:
        """Month of every day, 0 = January."""
        return self.dates.astype("datetime64[M]").astype(int) % 12


def write_csv(log: PlantLog, path: str | Path) -> None:
    stamps = log.start.astype("datetime64[h]") + np.arange(len(log.poa))
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for row in zip(stamps, log.poa, log.temp_air, log.power, log.rain):
            writer.writerow([str(row[0])] + ["" if np.isnan(v) else f"{v:.3f}" for v in row[1:]])


def _number(text: str | None) -> float:
    return float(text) if text not in (None, "") else float("nan")


def read_csv(path: str | Path, cleaned: list[str] | None = None) -> PlantLog:
    """Read an hourly CSV. Missing rows and empty cells become NaN, not zero."""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {"timestamp", "poa_wm2", "temp_air_c", "power_kw"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV has no data rows")
    stamps = np.array([np.datetime64(r["timestamp"].strip()) for r in rows]).astype("datetime64[h]")
    if len(np.unique(stamps)) != len(stamps):
        raise ValueError("duplicate hours in CSV: resample the log to one row per hour first")
    start = stamps.min().astype("datetime64[D]")
    n_hours = 24 * (int((stamps.max().astype("datetime64[D]") - start).astype(int)) + 1)
    index = (stamps - start.astype("datetime64[h]")).astype(int)

    def column(name: str) -> np.ndarray:
        out = np.full(n_hours, np.nan)
        out[index] = [_number(r.get(name)) for r in rows]
        return out

    return PlantLog(
        start=start,
        poa=column("poa_wm2"),
        temp_air=column("temp_air_c"),
        power=column("power_kw"),
        rain=np.nan_to_num(column("rain_mm")),
        cleaned=[np.datetime64(d, "D") for d in cleaned or []],
    )
