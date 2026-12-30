import numpy as np
import pytest

from pv_soiling.benchmark import score_policies
from pv_soiling.planner import SiteModel, advise, expected_cost, fixed_calendar, optimise


def site(rate=.004, rain=0.0, energy=500.0, **storm):
    return SiteModel(np.full(12, rate), np.full(12, rain), np.full(12, energy), **storm)


def test_matches_textbook_interval_without_rain():
    """No rain, constant dust: the best interval is sqrt(2C / (price * E * rate))."""
    plan = optimise(site(), price=.1, wash_cost=40)
    best = np.sqrt(2 * 40 / (.1 * 500 * .004))
    assert plan.threshold[100] / .004 == pytest.approx(best, abs=1.5)


def test_expected_cost_matches_hand_calculation():
    cost, washes = expected_cost(site(rate=.001), fixed_calendar(None), .1, 40, years=1)
    loss = .001 * np.arange(365)
    assert cost == pytest.approx(.1 * 500 * loss.sum(), rel=1e-6)
    assert washes == 0


def test_optimal_beats_every_calendar():
    s = site(rain=.03, storm_prob=.02, storm_size=.08)
    best, _ = expected_cost(s, optimise(s, .1, 60).threshold, .1, 60)
    for days in range(5, 121, 5):
        assert best <= expected_cost(s, fixed_calendar(days), .1, 60)[0]


def test_threshold_moves_the_right_way():
    base = optimise(site(), .1, 40).threshold[100]
    assert optimise(site(), .1, 80).threshold[100] > base
    assert optimise(site(), .2, 40).threshold[100] < base
    assert optimise(site(rain=.1), .1, 40).threshold[100] > base


def test_never_wash_when_it_cannot_pay():
    assert np.isinf(optimise(site(rain=.3), .1, 5000).threshold).all()


def test_rain_forecast_delays_a_wash():
    plan = optimise(site(rain=.02), .1, 40)
    dusty = plan.threshold[100] + .02
    assert advise(plan, 100, dusty).wash
    assert not advise(plan, 100, dusty, [.95]).wash
    assert advise(plan, 100, dusty, [0, 0, 0]).wash


def test_advice_agrees_with_the_plan():
    plan = optimise(site(rain=.02), .1, 40)
    for day in (0, 100, 200, 300):
        assert advise(plan, day, 0).threshold == pytest.approx(plan.threshold[day], abs=.0051)


def test_input_checks():
    with pytest.raises(ValueError):
        optimise(site(), 0, 40)
    with pytest.raises(ValueError):
        advise(optimise(site(), .1, 40), 0, .1, [1.5])


@pytest.mark.parametrize("climate", ["gulf-desert", "bekaa-valley"])
def test_planner_wins_on_years_it_has_not_seen(climate):
    costs = score_policies(climate, .1, 60, plants=3, years=4, first_seed=100)
    assert costs["planner"][0] == min(c for c, _ in costs.values())
