from dataclasses import replace

import numpy as np
import pytest

from pv_soiling.analyze import analyze, daily_index, energy
from pv_soiling.benchmark import naive_loss, score_losses
from pv_soiling.data import Plant, PlantLog
from pv_soiling.simulate import simulate

PLANT = Plant()
DAYS = 200


def plant_log(soiling, strings=None, rain_on=(), washed=(), seed=0, plant=PLANT):
    """Sunny plant with an exactly known dust and string history."""
    n = len(soiling)
    strings = np.ones(n) if strings is None else strings
    hour = np.arange(24)
    poa = np.tile(np.clip(900 * np.sin(np.pi * (hour - 6) / 12), 0, None) * ((hour > 6) & (hour < 18)), n)
    temp = np.full(n * 24, 25.0)
    noise = np.random.default_rng(seed).normal(1, .006, n)
    power = plant.expected_dc(poa, temp) * np.repeat(.95 * soiling * strings * noise, 24)
    rain = np.zeros(n * 24)
    rain[[d * 24 + 3 for d in rain_on]] = 8.0
    start = np.datetime64("2025-03-01")
    return PlantLog(start, poa, temp, np.minimum(power, plant.ac_limit_kw), rain,
                    [start + d for d in washed])


def ramp(rate, *cleanings, n=DAYS):
    edges = [0, *cleanings, n]
    return np.concatenate([1 - rate * np.arange(b - a) for a, b in zip(edges, edges[1:])])


def kinds(result):
    return [e.kind for e in result.events]


def true_loss(log, soiling, strings=None, system=.95):
    strings = np.ones(log.n_days) if strings is None else strings
    clean, dust, _ = energy(log, PLANT, system, soiling, strings)
    return dust / clean.sum()


def test_wash_and_rain_are_named():
    soiling = ramp(.002, 70, 140)
    log = plant_log(soiling, washed=[70], rain_on=[140])
    result = analyze(log, PLANT)
    assert kinds(result) == ["wash", "rain"]
    assert result.soiling_loss == pytest.approx(true_loss(log, soiling), abs=.006)
    assert result.baseline == pytest.approx(.95, abs=.008)


def test_dead_string_is_not_counted_as_dust():
    soiling, strings = ramp(.001, 100), np.ones(DAYS)
    strings[60:150] = .9
    log = plant_log(soiling, strings, washed=[100])
    result = analyze(log, PLANT)
    fault = next(e for e in result.events if e.kind == "string-fault")
    assert fault.day == pytest.approx(60, abs=1)
    assert fault.note.startswith("1 of 10")
    assert "repair" in kinds(result)
    assert result.soiling_loss == pytest.approx(true_loss(log, soiling, strings), abs=.008)
    assert naive_loss(result.index) > result.soiling_loss + .02


def test_storm_of_the_same_size_that_washes_off_is_dust():
    soiling = ramp(.001, 100)
    soiling[60:100] -= .10
    result = analyze(plant_log(soiling, washed=[100]), PLANT)
    assert "dust-storm" in kinds(result)
    assert "string-fault" not in kinds(result)


def test_fault_on_the_day_of_a_wash_is_still_seen():
    strings = np.ones(DAYS)
    strings[100:] = .9
    result = analyze(plant_log(ramp(.002, 100), strings, washed=[100]), PLANT)
    assert {"wash", "string-fault"} <= set(kinds(result))
    assert result.strings[-1] == pytest.approx(.9)


def test_no_cleaning_gives_a_warning():
    result = analyze(plant_log(ramp(.001)), PLANT)
    assert any("lower bound" in w for w in result.warnings)


def test_clipped_hours_do_not_hide_dust():
    small = replace(PLANT, ac_limit_kw=60.0)
    soiling = np.full(40, .9)
    index = daily_index(plant_log(soiling, plant=small), small)
    assert np.nanmean(index) == pytest.approx(.9 * .95, abs=.005)


def test_dust_behind_the_inverter_limit_is_free():
    tiny = replace(PLANT, ac_limit_kw=20.0)
    log = plant_log(np.full(40, .9), plant=tiny)
    _, dust, _ = energy(log, tiny, .95, np.full(40, .9), np.ones(40))
    _, unlimited, _ = energy(log, PLANT, .95, np.full(40, .9), np.ones(40))
    assert dust < .2 * unlimited


def test_missing_data_and_outages():
    log = plant_log(ramp(.002, 100), washed=[100])
    log.power[24 * 30:24 * 34] = np.nan
    log.power[24 * 50 + 10:24 * 50 + 14] = 0.0
    result = analyze(log, PLANT)
    assert np.isnan(result.index[30:34]).all()
    assert np.isfinite(result.index[50])
    assert kinds(result) == ["wash"]


def test_too_few_days():
    with pytest.raises(ValueError, match="usable days"):
        analyze(plant_log(ramp(.001, n=20)), PLANT)


def test_interval_brackets_estimate_and_is_reproducible():
    log, _ = simulate("bekaa-valley", seed=4)
    a, b = (analyze(log, PLANT, bootstrap=20, seed=1).interval for _ in range(2))
    assert a == b
    assert 0 <= a[0] < a[1] < .3


@pytest.mark.parametrize("climate", ["gulf-desert", "bekaa-valley"])
def test_accuracy_on_unseen_plants(climate):
    score = score_losses(climate, plants=10, bootstrap=0, first_seed=100)
    assert score.error < .012
    assert score.error < score.naive_error
    assert score.faults_found >= 7
