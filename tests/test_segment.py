import numpy as np
import pytest

from pv_soiling.segment import drop_outliers, fit_sawtooth, noise_sigma


def sawtooth(noise=0.0, seed=0):
    days = np.arange(90)
    clean = np.concatenate([1 - .003 * np.arange(40), 1 - .002 * np.arange(50)])
    return days, clean + np.random.default_rng(seed).normal(0, noise, 90)


def test_recovers_breakpoint_and_slopes():
    days, y = sawtooth(noise=.008)
    first, second = fit_sawtooth(days, y, noise_sigma(y))
    assert second.first == pytest.approx(40, abs=1)
    assert first.slope == pytest.approx(-.003, abs=.0004)
    assert second.slope == pytest.approx(-.002, abs=.0004)


def test_slope_is_never_positive():
    days = np.arange(40)
    y = .8 + .004 * days
    assert all(s.slope <= 0 for s in fit_sawtooth(days, y, .01))


def test_pure_noise_gives_one_segment():
    for seed in range(20):
        y = np.random.default_rng(seed).normal(1, .01, 200)
        assert len(fit_sawtooth(np.arange(200), y, noise_sigma(y))) == 1


def test_matches_brute_force_with_one_break():
    """The dynamic programme must reach the true optimum, not a local one."""
    rng = np.random.default_rng(4)
    x, y, sigma = np.arange(14), rng.normal(0, .02, 14) + np.repeat([1, .8], 7), .02

    def rss(i, j):
        slope, icept = np.polyfit(x[i:j], y[i:j], 1)
        if slope > 0:
            slope, icept = 0, y[i:j].mean()
        return ((y[i:j] - slope * x[i:j] - icept) ** 2).sum()

    penalty = 4 * sigma**2 * np.log(14)
    options = {(): rss(0, 14) + penalty}
    options |= {(k,): rss(0, k) + rss(k, 14) + 2 * penalty for k in range(4, 11)}
    options |= {(a, b): rss(0, a) + rss(a, b) + rss(b, 14) + 3 * penalty
                for a in range(4, 11) for b in range(a + 4, 11)}
    best = min(options, key=options.get)
    assert tuple(s.first for s in fit_sawtooth(x, y, sigma))[1:] == best


def test_outlier_removed_but_step_kept():
    days, y = sawtooth(noise=.005)
    y[20] -= .3
    keep = drop_outliers(y, noise_sigma(y))
    assert not keep[20]
    assert keep[36:44].all()


def test_too_short():
    with pytest.raises(ValueError):
        fit_sawtooth(np.arange(2), np.ones(2), .01)
