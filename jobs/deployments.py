"""Deployments as MapReduce jobs: the `observe` that `sim.methods` call.

Each call deploys a model on the simulator, writes the period's trips to a
file, and runs one MapReduce job over it: by default the verified reducer
(`jobs.verified`, `route_job` proved against `Spec.V2`), or with
`verified=False` the original float job `jobs.route_times`. The job's output
is all the method gets back. The log keeps one row per deployment (trips, job
seconds), which is where a method's cluster time comes from.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import jobs
import jobs.verified
from jobs.route_times import RouteTimes
from sim import trips
from sim.problem import Observation, Problem


@dataclass
class Deployments:
    problem: Problem
    trips: int  # trip records per deployment
    workdir: Path  # where the trip files go
    runner: str | None = None  # mrjob runner; None for `jobs.default_runner()`
    seed: int = 0
    keep: bool = False  # keep each deployment's trips file after its job
    attempts: int = 3  # tries per job before the run fails
    # The verified reducer (jobs.verified), or the float job (jobs.route_times).
    verified: bool = True
    log: list[dict[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        """Deploy `theta`; returns the mean minutes per route its job measured."""
        number = len(self.log) + 1
        path = self.workdir / f"deployment_{number:04d}.tsv"
        trips.write(self.problem, theta, path, self.trips, self._rng)
        # A shared cluster fails the odd job for reasons of its own; one failed job
        # should not end a run of hundreds, so try a few times before giving up.
        for attempt in range(self.attempts):
            try:
                if self.verified:
                    out = jobs.verified.run(
                        path, self.problem.lo, self.problem.hi, self.runner
                    )
                else:
                    out = jobs.run(RouteTimes, [str(path)], self.runner)
                break
            except Exception:
                if attempt == self.attempts - 1:
                    raise
                time.sleep(30 * (attempt + 1))
        if not self.keep:
            path.unlink()
        self.log.append(
            {"deployment": number, "trips": self.trips, "seconds": out.seconds}
        )
        if self.verified:
            # Already the estimate: mean clamped to the box, free flow where unseen.
            return np.array([out.rows[r][1] for r in range(self.problem.d)])
        return self.problem.estimate(observation(self.problem.d, out.rows))


def observation(d: int, rows: dict[int, tuple[int, float]]) -> Observation:
    """`jobs.route_times` output as an `Observation` over all d routes."""
    counts = np.zeros(d, dtype=int)
    minutes = np.full(d, np.nan)
    for route, (n, mean) in rows.items():
        counts[int(route)] = n
        minutes[int(route)] = mean
    return Observation(counts, minutes)
