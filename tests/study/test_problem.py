import numpy as np

from sim.problem import game_value
from tests.study.small import problem


def test_stable_point_is_a_fixed_point_with_no_gap():
    p = problem(sensitivity=4.0)
    theta = p.stable_point()
    assert np.allclose(p.mean(theta), theta, atol=1e-7)
    assert abs(p.gap([1.0], [theta])) < 1e-12
    assert abs(p.evi_gap([1.0], [theta])) < 1e-6


def test_a_model_that_is_wrong_about_its_own_traffic_has_a_gap():
    p = problem(sensitivity=4.0)
    theta = p.start()
    miss = theta - p.mean(theta)
    assert np.isclose(p.gap([1.0], [theta]), miss @ miss / (2 * p.d))
    assert p.evi_gap([1.0], [theta]) >= p.gap([1.0], [theta])


def test_mixture_of_models_right_on_their_own_days_can_beat_any_single_model():
    # Two models, each exactly right about the traffic it causes, would have a
    # negative gap: no single model is right on both days. With one stable
    # point the nearest thing is a mixture around it, whose gap must still be
    # no more than its EVI gap.
    p = problem(sensitivity=4.0)
    a, b = p.start(), p.stable_point()
    assert p.gap([0.5, 0.5], [a, b]) <= p.evi_gap([0.5, 0.5], [a, b]) + 1e-12


def test_game_value_is_the_maximum_over_the_box():
    rng = np.random.default_rng(0)
    p = problem(sensitivity=2.0)
    models = rng.uniform(p.lo, p.hi, (5, p.d))
    grads = rng.normal(size=(5, p.d))
    weights = rng.dirichlet(np.ones(5))
    value = game_value(p.lo, p.hi, weights, models, grads)
    for _ in range(200):
        other = rng.uniform(p.lo, p.hi)
        assert value >= weights @ np.sum(grads * (models - other), axis=1) - 1e-9


def test_sampled_trips_estimate_the_exact_route_times():
    p = problem(sensitivity=2.0, noise=0.4)
    theta = p.start()
    seen = p.sample(theta, 400_000, np.random.default_rng(0))
    assert seen.trips.sum() == 400_000
    assert np.allclose(p.estimate(seen), p.mean(theta), rtol=0.02)


def test_a_route_with_no_trips_counts_as_free_flow():
    p = problem(sensitivity=2.0, noise=0.4)
    seen = p.sample(p.start(), 3, np.random.default_rng(0))
    z = p.estimate(seen)
    assert np.all(z[seen.trips == 0] == p.lo[seen.trips == 0])


def test_feedback_grows_with_sensitivity():
    assert problem(0.2).rho() < 1 < problem(4.0).rho()
