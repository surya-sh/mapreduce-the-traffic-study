"""The experiments as a grid of independent runs, so a cluster can run them in parallel.

    python3 -m experiments.grid specs --region manhattan > specs.jsonl
    python3 jobs/experiment_grid.py -r hadoop ... specs.jsonl     # one run per map task
    python3 -m experiments.grid combine --region manhattan rows.jsonl

`python3 -m experiments` runs the same experiments in one process; this splits
them into units small enough for one map task each (one experiment, feedback
strength, method and seed), and `combine` turns the rows the units return
into the same tables in `results/<region>/`.
"""

import argparse
import csv
import json
import multiprocessing
import os
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np

import experiments as ex
from experiments import HOUR, TRIPS, curve, problem, reached, sampled
from experiments.__main__ import METHODS, SEEDS, TARGETS, grid
from sim import calibrate, manhattan
from sim.methods import cutting_plane, deploy_once, ogd, retrain
from sim.problem import Problem

SAMPLE_TRIPS = (300, 1_000, 3_000, 10_000, 30_000, 100_000, 1_000_000)
SIZES = ((10.0, 8.0), (8.0, 6.0), (6.0, 5.0), (4.0, 4.0), (3.0, 3.0), (2.5, 2.0))

Row = tuple[str, dict[str, object]]  # (table, row)


def specs(names: list[str]) -> Iterator[dict[str, object]]:
    """Every unit of the named experiments for the current region."""
    r = ex.region
    if "targets" in names:
        for s in r.sensitivities:
            for trips in (TRIPS, 0):
                for m in METHODS:
                    for seed in [str(x) for x in SEEDS] if trips else ["exact"]:
                        yield {
                            "exp": "targets",
                            "s": s,
                            "trips": trips,
                            "method": m,
                            "seed": seed,
                        }
    if "samples" in names:
        for s in r.samples:
            for trips in SAMPLE_TRIPS:
                for m in METHODS:
                    for seed in SEEDS:
                        yield {
                            "exp": "samples",
                            "s": s,
                            "trips": trips,
                            "method": m,
                            "seed": str(seed),
                        }
    if "derandomize" in names:
        for s in r.sweep:
            for m in ("cutting_plane", "ogd"):
                yield {"exp": "derandomize", "s": float(s), "method": m}
    if "dimension" in names and r is ex.MANHATTAN:
        for band, major in SIZES:
            for m in ("cutting_plane", "ogd"):
                yield {"exp": "dimension", "band": band, "major": major, "method": m}
    if "hours" in names:
        for s in r.sensitivities:
            for hour in range(24):
                yield {"exp": "hours", "s": s, "hour": hour}


def _part(ks: list[int], spec: dict[str, object]) -> list[int]:
    """The checkpoints this unit scores: all of them, or its share for "part": [i, n].

    A run is sequential and cheap; scoring it is an independent linear program
    per checkpoint and is what takes the time. So a slow run splits into n
    units that each rerun the method (deterministically, so identically) and
    score every n-th checkpoint; `combine` puts the curve back together.
    """
    i, n = spec.get("part", (0, 1))
    return ks[i::n]


def split(spec: dict[str, object], n: int) -> list[dict[str, object]]:
    """A targets or dimension unit as n units scoring interleaved checkpoints."""
    return [{**spec, "part": [i, n]} for i in range(n)]


def _where(spec: dict[str, object]) -> tuple[int, str | None, dict[str, object]]:
    """A unit's hour and month (Manhattan per-month networks), and the columns naming them.

    Units without "month" or "hour" run the study's base network at `HOUR`, and
    their rows carry no extra columns, so the study's tables keep their shape.
    """
    hour = int(spec.get("hour", HOUR))  # type: ignore[arg-type]
    month = spec.get("month")
    cols: dict[str, object] = {}
    if month is not None:
        cols["month"] = month
    if "hour" in spec:
        cols["hour"] = hour
    return hour, month, cols  # type: ignore[return-value]


def _observe(p: Problem, trips: int, seed: str):
    return p.mean if seed == "exact" else sampled(p, trips, int(seed))


def run(spec: dict[str, object]) -> list[Row]:
    """Execute one unit; returns the rows it adds to each table."""
    exp = spec["exp"]
    if exp in ("targets", "samples"):
        s, trips, name, seed = spec["s"], spec["trips"], spec["method"], spec["seed"]
        hour, month, where = _where(spec)
        p = problem(hour, s, month)
        rho = p.rho()
        if exp == "targets":
            k = ex.region.deployments if trips else ex.region.exact_deployments
            k = int(spec.get("deployments", k))  # type: ignore[arg-type]
            ks = grid(k)
        else:
            k = int(spec.get("deployments", ex.region.deployments))  # type: ignore[arg-type]
            ks = grid(k, dense=10, step=10)
        rows = curve(METHODS[name](p, _observe(p, trips, seed), k), _part(ks, spec))
        head = {
            **where,
            "sensitivity": s,
            "rho": rho,
            "trips": trips,
            "method": name,
            "seed": seed,
        }
        if exp == "samples":
            return [
                (
                    "samples.csv",
                    {**head, "k": r["k"], "gap": r["gap"], "eta_rms": r["eta_rms"]},
                )
                for r in rows
            ]
        once = p.gap(*deploy_once(p, p.mean).output())
        return [
            ("gap_curves.csv", {**head, **r, "deploy_once_gap": once}) for r in rows
        ]

    if exp == "derandomize":
        s, name = spec["s"], spec["method"]
        hour, month, where = _where(spec)
        p = problem(hour, s, month)
        k = int(spec.get("deployments", ex.region.deployments))  # type: ignore[arg-type]
        trace = (cutting_plane if name == "cutting_plane" else ogd)(p, p.mean, k)
        weights, models = trace.output()
        mixture = curve(trace, [trace.deployments])[0]
        center = weights @ models
        miss = center - p.mean(center)
        return [
            (
                "derandomize.csv",
                {
                    **where,
                    "sensitivity": s,
                    "rho": p.rho(),
                    "method": name,
                    "deployments": trace.deployments,
                    "mixture_gap": mixture["gap"],
                    "mixture_evi_gap": mixture["evi_gap"],
                    "mixture_eta_rms": mixture["eta_rms"],
                    "support": mixture["support"],
                    "spread": float(
                        np.sqrt(weights @ np.sum((models - center) ** 2, axis=1) / p.d)
                    ),
                    "mean_gap": p.gap([1.0], [center]),
                    "mean_eta_rms": float(np.sqrt(np.mean(miss**2))),
                },
            )
        ]

    if exp == "dimension":
        band, major, name = spec["band"], spec["major"], spec["method"]
        p = Problem.of(manhattan.calibrated(HOUR, 4.0, band, major), ex.NOISE)
        rho = p.rho()
        k = 60 + 12 * p.d if name == "cutting_plane" else 3000
        ks = _part(grid(k, dense=20, step=10), spec)
        head = {
            "d": p.d,
            "band_km": band,
            "major_km": major,
            "rho": rho,
            "method": name,
        }
        return [
            ("dimension_curves.csv", {**head, "k": r["k"], "gap": r["gap"]})
            for r in curve(METHODS[name](p, p.mean, k), ks)
        ]

    if exp == "hours":
        s, hour = spec["s"], spec["hour"]
        month = spec.get("month")
        if ex.region is ex.MANHATTAN:
            net = manhattan.calibrated(hour, s, month=month)
            p = Problem.of(net, ex.NOISE)
            load = {"vehicles_per_hour": float(net.demand.sum())}
        else:
            city = calibrate.midtown(hour, sensitivity=s)
            p = Problem.of(city.net, city.noise)
            load = {
                "load_uptown": float(city.load[0]),
                "load_crosstown": float(city.load[1]),
            }
        trace = retrain(p, p.mean, 60)
        return [
            (
                "rho_by_hour.csv",
                {
                    **({"month": month} if month is not None else {}),
                    "sensitivity": s,
                    "hour": hour,
                    **load,
                    "rho": p.rho(),
                    "retrain_gap": p.gap(*trace.output()),
                },
            )
        ]
    raise ValueError(f"unknown experiment {exp!r}")


def _run_in_worker(spec: dict[str, object]) -> list[Row]:
    """`run` in a fresh process (each sets its own region, one BLAS thread)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ex.region = ex.MANHATTAN if spec.get("region") == "manhattan" else ex.MIDTOWN
    return run(spec)


def combine(lines: list[str], out: Path | None = None) -> None:
    """Rows from the grid job (one JSON [table, row] per line) -> the tables (in `out`)."""
    tables: dict[str, list[dict[str, object]]] = defaultdict(list)
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # mrjob writes key<TAB>value; the value is [table, row].
        value = json.loads(line.split("\t", 1)[-1])
        table, row = value
        tables[table].append(row)
    out = out or ex.region.results
    out.mkdir(parents=True, exist_ok=True)
    if "gap_curves.csv" in tables:
        tables["deployments_to_target.csv"] = _needed(tables["gap_curves.csv"])
    if "dimension_curves.csv" in tables:
        tables["dimension.csv"].extend(_dimension(tables["dimension_curves.csv"]))
    where = ("month", "hour")  # present only in per-month runs
    order = {
        "gap_curves.csv": (*where, "sensitivity", "trips", "method", "seed", "k"),
        "samples.csv": (*where, "sensitivity", "trips", "method", "seed", "k"),
        "derandomize.csv": (*where, "sensitivity", "method"),
        "dimension.csv": ("d", "method", "target"),
        "dimension_curves.csv": ("d", "method", "k"),
        "rho_by_hour.csv": ("month", "sensitivity", "hour"),
        "deployments_to_target.csv": (
            *where,
            "sensitivity",
            "trips",
            "method",
            "target",
        ),
    }
    for table, rows in tables.items():
        keys = order.get(table, ())
        rows.sort(
            key=lambda r: tuple(
                str(r.get(k, "")).zfill(12)
                if isinstance(r.get(k), (int, float))
                else str(r.get(k, ""))
                for k in keys
            )
        )
        with (out / table).open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: f"{v:.6g}" if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )
        print(f"{len(rows)} rows -> {out / table}")


def _dimension(curves: list[dict[str, object]]) -> list[dict[str, object]]:
    """Deployments to each target per network size, from the (possibly split) curves."""
    runs: dict[tuple, list[dict]] = defaultdict(list)
    for row in curves:
        runs[(row["d"], row["band_km"], row["major_km"], row["method"])].append(row)
    out = []
    for (d, band, major, m), rows in sorted(runs.items()):
        rows.sort(key=lambda r: r["k"])
        for t in (0.1, 0.01, 0.001):
            out.append(
                {
                    "d": d,
                    "band_km": band,
                    "major_km": major,
                    "rho": rows[0]["rho"],
                    "method": m,
                    "target": t,
                    "deployments": reached(rows, t),
                }
            )
    return out


def _needed(curves: list[dict[str, object]]) -> list[dict[str, object]]:
    """Deployments to each target: the median over seeds of when each run got there for good."""
    runs: dict[tuple, list[dict]] = defaultdict(list)
    for row in curves:
        where = tuple((k, row[k]) for k in ("month", "hour") if k in row)
        key = (where, row["sensitivity"], row["trips"], row["method"], row["seed"])
        runs[key].append(row)
    hits: dict[tuple, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    meta: dict[tuple, dict] = {}
    for (where, s, trips, m, seed), rows in runs.items():
        rows.sort(key=lambda r: r["k"])
        for t in TARGETS:
            hits[(where, s, trips, m)][t].append(reached(rows, t))
        meta[(where, s, trips, m)] = {
            "rho": rows[0]["rho"],
            "deploy_once_gap": rows[0]["deploy_once_gap"],
        }
    out = []
    for (where, s, trips, m), by_target in sorted(
        hits.items(), key=lambda kv: str(kv[0])
    ):
        for t in TARGETS:
            found = np.sort(by_target[t])
            out.append(
                {
                    **dict(where),
                    "sensitivity": s,
                    "rho": meta[(where, s, trips, m)]["rho"],
                    "trips": trips,
                    "method": m,
                    "target": t,
                    "deployments": float(found[len(found) // 2]),
                    "deploy_once_gap": meta[(where, s, trips, m)]["deploy_once_gap"],
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["specs", "run", "combine"])
    parser.add_argument(
        "--region", choices=["midtown", "manhattan"], default="manhattan"
    )
    parser.add_argument(
        "--names",
        nargs="*",
        default=["targets", "samples", "derandomize", "dimension", "hours"],
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="run: parallel processes"
    )
    parser.add_argument("inputs", nargs="*")
    args = parser.parse_args()
    ex.region = ex.MANHATTAN if args.region == "manhattan" else ex.MIDTOWN
    if args.action == "specs":
        for spec in specs(args.names):
            print(json.dumps({**spec, "region": args.region}))
    elif args.action == "run":
        units = [json.loads(line) for line in sys.stdin if line.strip()]
        if args.workers <= 1:
            for spec in units:
                for table, row in run(spec):
                    print(json.dumps([table, row]), flush=True)
        else:
            # One process per unit, longest kinds first so the stragglers start early.
            rank = {
                "samples": 0,
                "targets": 1,
                "dimension": 2,
                "derandomize": 3,
                "hours": 4,
            }
            units.sort(key=lambda u: rank.get(u["exp"], 9))
            with multiprocessing.get_context("spawn").Pool(
                args.workers, maxtasksperchild=1
            ) as pool:
                for done, rows in enumerate(
                    pool.imap_unordered(_run_in_worker, units), 1
                ):
                    for table, row in rows:
                        print(json.dumps([table, row]), flush=True)
                    print(
                        f"{done}/{len(units)} units done", file=sys.stderr, flush=True
                    )
    else:
        lines = []
        for path in args.inputs or ["-"]:
            lines.extend(sys.stdin if path == "-" else open(path))
        combine(lines)


if __name__ == "__main__":
    main()
