"""Deployment strategies for the ETA model, run against the same `Problem`.

A method never sees the simulator. It gets `observe(theta)`: deploy the model
theta for a period and get back z, the mean minutes per route measured from
that period's trips. In the full pipeline one call is one MapReduce job
(`jobs.deployments`), so the number of calls is the method's cost.

- `deploy_once`: fit to pre-deployment traffic, never update.
- `retrain`: repeated retraining [PZMH20]: each deployment is the model fit to
  the traffic the previous one caused, theta_{t+1} = z_t.
- `ogd`: online gradient descent on the losses l(z_t; .), handing over the
  uniform mixture of every model it deployed [FP26, Corollary 2].
- `cutting_plane`: Algorithm 1 of Farina & Perdomo (arXiv 2609.14065). Each
  deployment's gradient cuts the set of candidate models in half; afterwards a
  linear program picks mixture weights over the deployed models.

The paper runs its Phase I with the volumetric cutting-plane method of Jiang et
al. (2020). This file uses the analytic-center cutting-plane method instead, a
standard stand-in that is far simpler to implement and also needs about
d log(1/eps) cuts in practice, though without the volumetric method's
worst-case guarantee. The cuts, the transcript and the weight extraction
(Phase II) are the paper's.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from sim.problem import Problem, game_value

LP_SECONDS = 60.0  # per weight-extraction linear program

# Deploy a model; get back the mean minutes per route it measured, inside the box.
Observe = Callable[[np.ndarray], np.ndarray]


@dataclass
class Trace:
    """What a method deployed, what it saw, and the mixture it would hand over."""

    name: str
    # Which mixture `output` is: the "first" model, the "next" one retraining
    # would deploy, the "uniform" mixture of all deployed, or LP "weights".
    kind: str
    problem: Problem
    models: list[np.ndarray] = field(default_factory=list)  # deployed, in order
    seen: list[np.ndarray] = field(default_factory=list)  # z measured under each
    # LP mixtures already handed over, by k: a later k whose linear program
    # stalls may hand over one of these again (see `extract_weights`).
    handed: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def deployments(self) -> int:
        return len(self.models)

    def grads(self, k: int | None = None) -> np.ndarray:
        """The gradient estimate at each of the first k deployments."""
        k = self.deployments if k is None else k
        return (np.array(self.models[:k]) - np.array(self.seen[:k])) / self.problem.d

    def output(self, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(weights, models): the mixture handed over after the first k deployments."""
        k = self.deployments if k is None else k
        if self.kind == "first":
            return np.ones(1), np.array(self.models[:1])
        if self.kind == "next":
            return np.ones(1), np.array(self.seen[k - 1 : k])
        models = np.array(self.models[:k])
        if self.kind == "uniform":
            return np.full(k, 1 / k), models
        earlier = [j for j in self.handed if j < k]
        previous = None
        if earlier:
            j = max(earlier)
            previous = np.concatenate([self.handed[j], np.zeros(k - j)])
        weights, _ = extract_weights(self.problem, models, self.grads(k), previous)
        self.handed[k] = weights
        return weights, models

    def mean(self, k: int | None = None) -> np.ndarray:
        """The mixture collapsed to one model: its mean (the paper's derandomization)."""
        weights, models = self.output(k)
        return weights @ models


def deploy_once(problem: Problem, observe: Observe) -> Trace:
    trace = Trace("Deploy once, never update", "first", problem)
    theta = problem.start()
    trace.models.append(theta)
    trace.seen.append(observe(theta))
    return trace


def retrain(problem: Problem, observe: Observe, deployments: int) -> Trace:
    trace = Trace("Repeated retraining [PZMH20]", "next", problem)
    theta = problem.start()
    for _ in range(deployments):
        z = observe(theta)
        trace.models.append(theta)
        trace.seen.append(z)
        theta = z  # the minimizer of the squared loss on this period's data
    return trace


def ogd(
    problem: Problem,
    observe: Observe,
    deployments: int,
    strongly_convex: bool = True,
) -> Trace:
    """Online gradient descent, one step per deployment [FP26, Corollary 2].

    With `strongly_convex` the step is 1 / (gamma t), gamma = 1/d, which for
    this loss makes each model the running mean of everything measured so far
    (so it is also FP26's "smoothed retraining", follow-the-leader). Otherwise
    it is the general convex step D / (G sqrt(t)), with D the box's diameter
    and G = D / d the gradient bound.
    """
    trace = Trace("OGD mixture [FP26]", "uniform", problem)
    d = problem.d
    theta = problem.start()
    for t in range(1, deployments + 1):
        z = observe(theta)
        trace.models.append(theta)
        trace.seen.append(z)
        step = d / t if strongly_convex else d / np.sqrt(t)
        theta = problem.clip(theta - step * (theta - z) / d)
    return trace


def cutting_plane(
    problem: Problem,
    observe: Observe,
    deployments: int,
    target: float | None = None,
) -> Trace:
    """Phase I of the paper's Algorithm 1, with analytic-center queries.

    The search region starts as the box. Each round deploys its analytic center
    theta_t, estimates the gradient g_t from the trips, and keeps the half
    {theta' : <g_t, theta' - theta_t> <= 0}. The box is Theta itself, so every
    query is deployable and the paper's separation-oracle branch never runs.

    Stops after `deployments`, or once the transcript certifies an empirical
    gap of at most `target` (the linear program of `extract_weights`, which
    costs no deployment), or when the region has no interior left, numerically too:
    after thousands of cuts around a converged model the slacks underflow and the center
    is no longer a number (sensitivity 32, 2025-02 at 17:00: from cut 2,505 on).
    """
    trace = Trace("Cutting-plane mixture [FP]", "weights", problem)
    d = problem.d
    eye = np.eye(d)
    a = np.vstack([eye, -eye])  # region: a @ theta <= b
    b = np.concatenate([problem.hi, -problem.lo])
    theta = (problem.lo + problem.hi) / 2
    for _ in range(deployments):
        centered = _analytic_center(a, b, theta)
        if centered is None:
            break
        theta, hessian = centered
        z = observe(theta)
        trace.models.append(theta)
        trace.seen.append(z)
        g = (theta - z) / d
        norm = float(np.linalg.norm(g))
        if norm < 1e-14:  # a zero gradient is already an exact certificate
            break
        if target is not None:
            models = np.array(trace.models)
            if extract_weights(problem, models, trace.grads())[1] <= target:
                break
        g = g / norm
        a = np.vstack([a, g])
        b = np.append(b, g @ theta)
        # theta now sits on the new cut. Step into the region: half way along
        # the cut's normal inside theta's Dikin ellipsoid, which the old
        # region contains.
        try:
            back = np.linalg.solve(hessian, g)
        except np.linalg.LinAlgError:
            break
        theta = theta - 0.5 * back / np.sqrt(g @ back)
        if not np.isfinite(theta).all():
            break
    return trace


def extract_weights(
    problem: Problem,
    models: np.ndarray,
    grads: np.ndarray,
    previous: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Phase II: weights minimizing the transcript's empirical game value.

    Solves min over the simplex of max over theta' in Theta of
    sum_i w_i <g_i, theta_i - theta'>, a linear program because Theta is a box:
    the inner maximum is sum_r max(-G_r lo_r, -G_r hi_r) with G = sum_i w_i g_i.
    Returns the weights and the value they achieve.

    `previous`, weights over the same k models (an earlier mixture padded with
    zeros), is a candidate when the program gives no usable answer.
    """
    k, d = models.shape
    # The value is linear in the gradients, so scale them to order 1: once the
    # cutting plane has converged they are tiny and HiGHS loses its footing.
    scale = float(np.abs(grads).max()) or 1.0
    g = grads / scale
    # Variables: w (k), then u (d) with u_r >= -G_r lo_r and u_r >= -G_r hi_r.
    cost = np.concatenate([np.sum(g * models, axis=1), np.ones(d)])
    upper = np.vstack(
        [
            np.hstack([-(g * problem.lo).T, -np.eye(d)]),
            np.hstack([-(g * problem.hi).T, -np.eye(d)]),
        ]
    )
    simplex = np.concatenate([np.ones(k), np.zeros(d)])[None, :]
    solved = linprog(
        cost,
        A_ub=upper,
        b_ub=np.zeros(2 * d),
        A_eq=simplex,
        b_eq=[1.0],
        bounds=[(0, None)] * k + [(None, None)] * d,
        method="highs",
        # A converged transcript is highly degenerate and the simplex can stall on
        # it for hours; past the limit HiGHS returns its best feasible point, which
        # is used below with its own (honestly computed) value.
        options={"time_limit": LP_SECONDS},
    )
    if solved.x is not None and (solved.success or solved.x[:k].sum() > 0):
        # A feasible point HiGHS could not certify optimal is still a mixture;
        # its value is computed below, so nothing is overstated.
        weights = np.clip(solved.x[:k], 0.0, None)
        weights[weights < 1e-12] = 0.0
        weights /= weights.sum()
    else:
        # No usable answer: the best of the single deployed models and `previous`,
        # all valid mixtures. Past about 1,000 cuts around a converged model the
        # program is so degenerate that HiGHS (simplex and interior point alike)
        # can run out its time limit without a feasible point, and a lone model
        # is far worse than the mixture of the checkpoint before (sw1209,
        # 2024-04 at 17:00, sensitivity 24: from k 2,029 on).
        candidates = list(np.eye(k))
        if previous is not None:
            candidates.append(np.asarray(previous, dtype=float))
        values = [
            game_value(problem.lo, problem.hi, w, models, grads) for w in candidates
        ]
        weights = candidates[int(np.argmin(values))]
    return weights, game_value(problem.lo, problem.hi, weights, models, grads)


def _analytic_center(
    a: np.ndarray, b: np.ndarray, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """The point of {a x <= b} maximizing sum log(b - a x), and the Hessian there.

    Damped Newton from the strictly interior point `x`. None when `x` is not
    interior or the region has become too thin to center in.
    """
    slack = b - a @ x
    if slack.min() <= 0:
        return None
    for _ in range(100):
        inverse = 1 / slack
        gradient = a.T @ inverse
        hessian = (a.T * inverse**2) @ a
        if not (np.isfinite(hessian).all() and np.isfinite(gradient).all()):
            return None  # too thin to center in at double precision
        try:
            step = -np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return None
        decrement = float(-gradient @ step)
        if decrement < 1e-12:
            return x, hessian
        # Stay interior, then backtrack until the barrier has decreased enough.
        t = 1.0
        change = a @ step
        value = -np.log(slack).sum()
        while t > 1e-12:
            trial = slack - t * change
            if trial.min() > 0 and -np.log(trial).sum() <= value - 0.25 * t * decrement:
                break
            t /= 2
        else:
            return x, hessian
        x = x + t * step
        slack = b - a @ x
    hessian = (a.T * (1 / slack) ** 2) @ a
    return (x, hessian) if np.isfinite(hessian).all() else None
