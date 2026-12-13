"""Synthetic trip records: what a deployment period on the network would log.

Each record is one trip, `route<TAB>minutes`, the input `jobs.route_times`
reads. A trip's route follows the flows the deployed model causes and its
minutes are the route's realized time with log-normal noise of mean 1, so the
job's per-route mean recovers `Network.times`. Counterfactual traffic (what
drivers would do under a model nobody deployed) cannot come from historical
data, which is why these are simulated; the network they come from is
calibrated on real trips and counts (`sim.calibrate`).
"""

from pathlib import Path

import numpy as np

from sim.problem import Problem


def write(
    problem: Problem,
    theta: np.ndarray,
    path: Path,
    trips: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Write `trips` trips logged while `theta` is deployed; returns trips per route."""
    net = problem.net
    shares = net.respond(theta)
    flow = net.flows(shares)
    counts = rng.multinomial(trips, flow / flow.sum())
    times = net.times(shares)
    sigma = problem.noise
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for route in np.flatnonzero(counts):
            noise = rng.lognormal(-(sigma**2) / 2, sigma, counts[route])
            f.writelines(f"{route}\t{m:.3f}\n" for m in times[route] * noise)
    return counts
