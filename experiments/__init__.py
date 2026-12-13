"""The study: every method on the calibrated Midtown network, written to `results/`.

    python3 -m experiments                 # all of them (a few minutes)
    python3 -m experiments hours targets   # some of them

Each experiment writes one CSV that `notebooks/report.ipynb` reads:

- `hours`       rho_by_hour.csv        feedback strength through the day
- `targets`     gap_curves.csv,        stability gap after k deployments, per method
                deployments_to_target.csv   and deployments needed per accuracy target (RQ1)
- `samples`     samples.csv            trips per deployment against deployments (RQ2)
- `derandomize` derandomize.csv        the mixture's mean as feedback grows (RQ3)
- `dimension`   dimension.csv          cutting-plane deployments against model size
- `mapreduce`   mapreduce_runs.csv     the methods with every deployment a MapReduce job

Deployments are sampled in memory (`Problem.sample`) except in `mapreduce`,
which runs `jobs.route_times` for each one. Seeds are fixed, so reruns
reproduce the files.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sim import calibrate, manhattan
from sim.methods import Observe, Trace
from sim.midtown import network, routes
from sim.problem import Problem

HOUR = 17  # the weekday evening peak
TRIPS = 100_000  # trip records per deployment, about a week of peak hours


@dataclass(frozen=True)
class Region:
    """Where the study runs, and the settings that differ between regions."""

    name: str
    results: Path  # where its tables go
    sensitivities: tuple[float, ...]  # for hours and targets
    sweep: tuple[float, ...]  # for derandomize
    samples: tuple[float, ...]  # for samples
    deployments: int  # learning deployments per run (sampled)
    exact_deployments: int  # with exact observations
    mapreduce: dict[str, int]  # deployments per method when each is a job


MIDTOWN = Region(
    "midtown",
    calibrate.RESULTS,
    (0.25, 0.5, 1.0, 2.0, 4.0),
    (0.1, 0.15, 0.25, 0.4, 0.6, 1, 1.5, 2, 3, 4, 5, 6, 8, 12, 16),
    (0.25, 1.0),
    600,
    900,
    {"retrain": 30, "ogd": 300, "cutting_plane": 300},
)
MANHATTAN = Region(
    "manhattan",
    calibrate.RESULTS / "manhattan",
    (0.5, 1.0, 4.0, 16.0),
    (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128),
    (0.5, 4.0),
    1500,
    1800,
    {"retrain": 60, "ogd": 1000, "cutting_plane": 1000},
)
region = MIDTOWN  # set by `python3 -m experiments --region`
NOISE = 0.4  # log-normal sigma of one trip record (the taxi spread at the peak)


def problem(
    hour: int = HOUR, sensitivity: float = 1.0, month: str | None = None
) -> Problem:
    """The calibrated problem for the current region (Midtown: the toy network without the tables).

    `month` ("YYYY-MM", Manhattan only) uses that month's demand and calibration
    (`ingest.months`) instead of the study's base tables.
    """
    if region is MANHATTAN:
        net = manhattan.calibrated(hour, sensitivity, month=month)
        return Problem.of(net, NOISE)
    if month is not None:
        raise ValueError("per-month networks exist for Manhattan only")
    if calibrate.available():
        city = calibrate.midtown(hour, sensitivity=sensitivity)
        return Problem.of(city.net, city.noise)
    return Problem.of(network(routes(), sensitivity=sensitivity), 0.3)


def sampled(p: Problem, trips: int, seed: int) -> Observe:
    """`observe` from `trips` simulated trips per deployment, without a job."""
    rng = np.random.default_rng(seed)
    return lambda theta: p.estimate(p.sample(theta, trips, rng))


def curve(trace: Trace, ks: Sequence[int]) -> list[dict[str, float]]:
    """How good the method's output is after each k in `ks` deployments.

    `gap` is the stability gap (minutes squared), `eta_rms` the root-mean-square
    ETA error in minutes of the mixture's models on the traffic each causes.
    """
    p = trace.problem
    means = [p.mean(m) for m in trace.models]
    rows = []
    for k in ks:
        if k > trace.deployments:
            break
        weights, models = trace.output(k)
        exact = (
            means[:k]
            if len(models) == k and trace.kind != "next"
            else [p.mean(m) for m in models]
        )
        own = float(weights @ np.sum((models - np.array(exact)) ** 2, axis=1) / p.d)
        rows.append(
            {
                "k": k,
                "gap": p.gap(weights, models, exact),
                "evi_gap": p.evi_gap(weights, models, exact),
                "eta_rms": float(np.sqrt(own)),
                "support": int(np.count_nonzero(weights)),
            }
        )
    return rows


def reached(rows: list[dict[str, float]], target: float) -> float:
    """The first k from which the gap stays at most `target` (NaN if it never does).

    "Stays", through the end of the run, because a gap can dip under a target
    by luck and come back: the weights that minimize the cutting plane's own
    certificate are not the ones that minimize this gap, and retraining on
    noisy trips wanders.
    """
    k = float("nan")
    for row in reversed(rows):
        if row["gap"] > target:
            break
        k = row["k"]
    return k
