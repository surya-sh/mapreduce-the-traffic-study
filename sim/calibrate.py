"""Midtown's network from real data: NYSDOT volumes and TLC taxi speeds.

`midtown(hour)` builds the same routes as `sim.midtown`, with numbers that come
from the two small tables in `results/` instead of guesses:

- `hourly_speeds.csv` (`jobs.trip_speeds` over TLC trips): how many minutes a
  mile takes, uptown and crosstown, in every hour. The fastest hour is free
  flow. An hour's pace over the free-flow pace is that hour's BPR ratio
  1 + 0.15 x^4, which gives x, the hour's volume over capacity.
- `route_volumes.csv` (`ingest.volumes`, NYSDOT counts): each route's peak-hour
  volume. A route's capacity is that volume over its group's largest x, so at
  the most congested hour, with drivers split as counted, the network
  reproduces both the counted volumes and the measured speeds.

Demand in any other hour is that hour's x times the group's capacity. What the
data cannot tell is how hard drivers chase a prediction (`sensitivity`); that
stays the experiment's knob. A route's length, and 12th Avenue being twice as
fast as the other avenues, are still `sim.midtown`'s guesses.
"""

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from sim.midtown import GROUPS, Route, routes
from sim.network import Network

RESULTS = Path(__file__).resolve().parent.parent / "results"
_MILE = 1609.344  # meters


@dataclass(frozen=True)
class Midtown:
    routes: list[Route]
    net: Network
    noise: float  # log-normal sigma of one trip's minutes around its route's time
    hour: int
    load: np.ndarray  # volume over capacity per group, with drivers split by habit
    free_mph: np.ndarray  # free-flow taxi speed per group


def available() -> bool:
    """Whether the calibration tables exist (they are committed with the repo)."""
    return (RESULTS / "hourly_speeds.csv").exists() and (
        RESULTS / "route_volumes.csv"
    ).exists()


def paces(days: str = "weekday") -> dict[str, np.ndarray]:
    """Minutes per mile by hour, per group, plus `trips` and `log_pace_sd` likewise."""
    out = {
        key: np.full((len(GROUPS), 24), np.nan) for key in ("pace", "trips", "spread")
    }
    with (RESULTS / "hourly_speeds.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["days"] != days:
                continue
            g, h = GROUPS.index(row["group"]), int(row["hour"])
            out["pace"][g, h] = float(row["minutes_per_mile"])
            out["trips"][g, h] = float(row["trips"])
            out["spread"][g, h] = float(row["log_pace_sd"])
    return out


def loads(days: str = "weekday") -> np.ndarray:
    """Volume over capacity per (group, hour), from pace against the fastest hour."""
    pace = paces(days)["pace"]
    ratio = pace / pace.min(axis=1, keepdims=True)
    # The fastest hour is free flow by definition, which would mean no traffic
    # at all; BPR is flat down there, so call it a nominal tenth of capacity.
    return np.maximum(((ratio - 1) / 0.15) ** 0.25, 0.1)


def midtown(hour: int = 17, days: str = "weekday", sensitivity: float = 8.0) -> Midtown:
    """The calibrated network at `hour` (0 to 23) of a weekday or weekend day."""
    table = paces(days)
    free_pace = table["pace"].min(axis=1)  # minutes per mile, per group
    x = loads(days)

    with (RESULTS / "route_volumes.csv").open(newline="") as f:
        peak = {
            row["route"]: float(row["peak_hour_volume"]) for row in csv.DictReader(f)
        }

    toy = routes()
    out, capacity, free_flow = [], [], []
    for r in toy:
        # sim.midtown has 12th Avenue twice as fast as the other avenues.
        boost = r.speed / min(t.speed for t in toy if t.group == r.group)
        minutes = r.length / _MILE * free_pace[r.group] / boost
        cap = peak[r.label] / x[r.group].max()
        out.append(replace(r, speed=r.length / (minutes * 60), capacity=cap))
        capacity.append(cap)
        free_flow.append(minutes)

    group = np.array([r.group for r in out])
    capacity_ = np.array(capacity)
    demand = np.array(
        [x[g, hour] * capacity_[group == g].sum() for g in range(len(GROUPS))]
    )
    net = Network(np.array(free_flow), capacity_, group, demand, sensitivity)
    return Midtown(
        out,
        net,
        float(np.mean(table["spread"][:, hour])),
        hour,
        x[:, hour],
        60 / free_pace,
    )
