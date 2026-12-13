import numpy as np

from sim.methods import cutting_plane, deploy_once, extract_weights, ogd, retrain
from sim.problem import game_value
from tests.study.small import problem


def test_retraining_settles_under_weak_feedback():
    p = problem(sensitivity=0.2)
    assert p.rho() < 1
    trace = retrain(p, p.mean, 40)
    assert p.gap(*trace.output()) < 1e-10


def test_retraining_does_not_settle_under_strong_feedback():
    p = problem(sensitivity=4.0)
    assert p.rho() > 1
    trace = retrain(p, p.mean, 200)
    assert p.gap(*trace.output()) > 0.1


def test_deploy_once_keeps_its_first_model():
    p = problem(sensitivity=4.0)
    trace = deploy_once(p, p.mean)
    weights, models = trace.output()
    assert trace.deployments == 1 and np.allclose(models[0], p.start())
    assert weights.tolist() == [1.0]


def test_cutting_plane_finds_a_stable_mixture_where_retraining_fails():
    p = problem(sensitivity=4.0)
    trace = cutting_plane(p, p.mean, 150)
    weights, models = trace.output()
    assert np.isclose(weights.sum(), 1) and np.all(weights >= 0)
    assert np.all(models >= p.lo - 1e-9) and np.all(models <= p.hi + 1e-9)
    assert p.evi_gap(weights, models) < 1e-4
    assert p.gap(weights, models) <= p.evi_gap(weights, models) + 1e-12
    # A basic solution of the weights' linear program mixes about d models.
    assert np.count_nonzero(weights) <= p.d + 1


def test_cutting_plane_stops_at_its_target():
    p = problem(sensitivity=4.0)
    trace = cutting_plane(p, p.mean, 500, target=1e-2)
    assert trace.deployments < 150
    weights, models = trace.output()
    assert extract_weights(p, models, trace.grads())[1] <= 1e-2


def test_cutting_plane_tolerates_sampled_gradients():
    p = problem(sensitivity=4.0, noise=0.3)
    rng = np.random.default_rng(0)
    trace = cutting_plane(
        p, lambda theta: p.estimate(p.sample(theta, 200_000, rng)), 150
    )
    assert p.gap(*trace.output()) < 0.05


def test_extracted_weights_minimize_the_game_value():
    p = problem(sensitivity=4.0)
    trace = cutting_plane(p, p.mean, 40)
    models, grads = np.array(trace.models), trace.grads()
    weights, value = extract_weights(p, models, grads)
    assert np.isclose(value, game_value(p.lo, p.hi, weights, models, grads))
    rng = np.random.default_rng(0)
    for other in rng.dirichlet(np.ones(len(models)), 50):
        assert value <= game_value(p.lo, p.hi, other, models, grads) + 1e-9


def test_ogd_with_strongly_convex_steps_is_the_running_mean_of_what_it_saw():
    p = problem(sensitivity=4.0)
    trace = ogd(p, p.mean, 30)
    for t in range(1, 30):
        assert np.allclose(trace.models[t], np.mean(trace.seen[:t], axis=0))


def test_ogd_mixture_gap_shrinks_with_deployments():
    p = problem(sensitivity=4.0)
    trace = ogd(p, p.mean, 400)
    assert (
        p.gap(*trace.output(400)) < p.gap(*trace.output(100)) < p.gap(*trace.output(25))
    )
    weights, _ = trace.output(400)
    assert np.allclose(weights, 1 / 400)


def test_the_mean_of_a_stable_mixture_is_stable_under_weak_feedback():
    # Theorem 2 of Farina & Perdomo: rho <= 1 lets the mixture be derandomized.
    p = problem(sensitivity=0.2)
    assert p.rho() < 1
    trace = cutting_plane(p, p.mean, 150)
    alpha = p.evi_gap(*trace.output())
    assert p.gap([1.0], [trace.mean()]) <= alpha + 1e-9


def test_cutting_plane_stops_when_its_region_is_too_thin_to_center_in(monkeypatch):
    """Thousands of cuts around a converged model underflow the slacks: the method stops,
    and every model it deployed is a number (no NaN reaches the weights' LP)."""
    import sim.methods as methods

    real, calls = methods._analytic_center, {"n": 0}

    def thinning(a, b, x):
        calls["n"] += 1
        if calls["n"] > 5:  # slacks of 1e-170: 1 / slack**2 overflows
            return real(a, a @ x + 1e-170, x)
        return real(a, b, x)

    monkeypatch.setattr(methods, "_analytic_center", thinning)
    p = problem(sensitivity=4.0)
    trace = methods.cutting_plane(p, p.mean, 50)
    assert trace.deployments == 5
    assert np.isfinite(np.array(trace.models)).all()
    weights, _ = trace.output()
    assert np.isclose(weights.sum(), 1.0)


def test_a_stalled_weights_program_hands_over_the_previous_mixture(monkeypatch):
    """When the LP gives no usable answer at k, the mixture handed over at an earlier
    checkpoint (padded with zeros) is kept if it beats every single model."""
    import sim.methods as methods

    p = problem(sensitivity=4.0)
    trace = methods.cutting_plane(p, p.mean, 40)
    w20, _ = trace.output(20)
    real = methods.linprog

    def stalled(*a, **kw):
        out = real(*a, **kw)
        out.x, out.success = None, False  # what HiGHS returns past its time limit
        return out

    monkeypatch.setattr(methods, "linprog", stalled)
    weights, models = trace.output(40)
    grads = trace.grads(40)
    padded = np.concatenate([w20, np.zeros(20)])
    singles = [game_value(p.lo, p.hi, e, models, grads) for e in np.eye(40)]
    value = game_value(p.lo, p.hi, padded, models, grads)
    assert value < min(singles)  # so the earlier mixture should win
    assert np.allclose(weights, padded)

    # Without an earlier mixture only the single models are left.
    fresh = methods.cutting_plane(p, p.mean, 40)
    lone, _ = fresh.output(40)
    assert np.count_nonzero(lone) == 1
