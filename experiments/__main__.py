"""`python3 -m experiments [name ...]` runs the study; see the package docstring."""

import argparse
import csv
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

import experiments as ex
from experiments import HOUR, TRIPS, curve, problem, reached, sampled
from jobs.deployments import Deployments
from sim import calibrate, manhattan
from sim.methods import Observe, Trace, cutting_plane, deploy_once, ogd, retrain
from sim.problem import Problem

SEEDS = (0, 1, 2)
TARGETS = (3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.001, 0.0001)

Method = Callable[[Problem, Observe, int], Trace]
METHODS: dict[str, Method] = {
    "retrain": retrain,
    "ogd": ogd,
    "cutting_plane": cutting_plane,
}


def grid(deployments: int, dense: int = 20, step: int = 5) -> list[int]:
    """Every k up to `dense`, then every `step`-th up to `deployments`.

    Scoring a cutting-plane run solves a linear program per k, so on a long run
    the step widens to keep about 80 points.
    """
    step = max(step, (deployments - dense) // 80)
    return [
        *range(1, min(dense, deployments) + 1),
        *range(dense + step, deployments + 1, step),
    ]


def save(name: str, rows: list[dict[str, object]]) -> None:
    out = ex.region.results
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()}
            )
    print(f"  {len(rows)} rows -> {path.relative_to(calibrate.RESULTS.parent)}")


def observers(p: Problem, trips: int) -> list[tuple[str, Callable[[], Observe]]]:
    """(seed label, fresh `observe`) pairs: exact when `trips` is 0."""
    if trips == 0:
        return [("exact", lambda: p.mean)]
    return [(str(s), lambda s=s: sampled(p, trips, s)) for s in SEEDS]


def hours() -> None:
    """Feedback strength rho for every hour of a weekday, and whether retraining settles."""
    rows: list[dict[str, object]] = []
    for sensitivity in ex.region.sensitivities:
        for hour in range(24):
            if ex.region is ex.MANHATTAN:
                net = manhattan.calibrated(hour, sensitivity)
                p = Problem.of(net, ex.NOISE)
                load = {"vehicles_per_hour": float(net.demand.sum())}
            else:
                city = calibrate.midtown(hour, sensitivity=sensitivity)
                p = Problem.of(city.net, city.noise)
                load = {
                    "load_uptown": float(city.load[0]),
                    "load_crosstown": float(city.load[1]),
                }
            trace = retrain(p, p.mean, 60)
            rows.append(
                {
                    "sensitivity": sensitivity,
                    "hour": hour,
                    **load,
                    "rho": p.rho(),
                    "retrain_gap": p.gap(*trace.output()),
                }
            )
        print(f"  sensitivity {sensitivity} done")
    save("rho_by_hour.csv", rows)


def targets() -> None:
    """RQ1: the stability gap after k deployments, and deployments per accuracy target."""
    curves: list[dict[str, object]] = []
    needed: list[dict[str, object]] = []
    for sensitivity in ex.region.sensitivities:
        p = problem(HOUR, sensitivity)
        rho = p.rho()
        base = deploy_once(p, p.mean)
        print(f"  sensitivity {sensitivity}: rho {rho:.2f}")
        for trips in (TRIPS, 0):
            deployments = (
                ex.region.deployments if trips else ex.region.exact_deployments
            )
            ks = grid(deployments)
            for name, method in METHODS.items():
                hits: dict[float, list[float]] = {t: [] for t in TARGETS}
                for seed, observe in observers(p, trips):
                    rows = curve(method(p, observe(), deployments), ks)
                    for row in rows:
                        curves.append(
                            {
                                "sensitivity": sensitivity,
                                "rho": rho,
                                "trips": trips,
                                "method": name,
                                "seed": seed,
                                **row,
                            }
                        )
                    for t in TARGETS:
                        hits[t].append(reached(rows, t))
                for t in TARGETS:
                    needed.append(
                        {
                            "sensitivity": sensitivity,
                            "rho": rho,
                            "trips": trips,
                            "method": name,
                            "target": t,
                            # NaN (never reached) sorts last, so the median is
                            # NaN unless most seeds got there.
                            "deployments": float(np.sort(hits[t])[len(hits[t]) // 2]),
                            "deploy_once_gap": p.gap(*base.output()),
                        }
                    )
    save("gap_curves.csv", curves)
    save("deployments_to_target.csv", needed)


def samples() -> None:
    """RQ2: how the gap after k deployments depends on trips per deployment."""
    rows: list[dict[str, object]] = []
    k_last = ex.region.deployments
    ks = grid(k_last, dense=10, step=10)
    for sensitivity in ex.region.samples:
        p = problem(HOUR, sensitivity)
        rho = p.rho()
        for trips in (300, 1_000, 3_000, 10_000, 30_000, 100_000, 1_000_000):
            print(f"  sensitivity {sensitivity}, {trips:,} trips per deployment")
            for name, method in METHODS.items():
                for seed, observe in observers(p, trips):
                    for row in curve(method(p, observe(), k_last), ks):
                        rows.append(
                            {
                                "sensitivity": sensitivity,
                                "rho": rho,
                                "trips": trips,
                                "method": name,
                                "seed": seed,
                                "k": row["k"],
                                "gap": row["gap"],
                                "eta_rms": row["eta_rms"],
                            }
                        )
    save("samples.csv", rows)


def derandomize() -> None:
    """RQ3: the mixture against its mean (one model) as feedback strength grows."""
    rows: list[dict[str, object]] = []
    k_last = ex.region.deployments
    for sensitivity in ex.region.sweep:
        p = problem(HOUR, float(sensitivity))
        rho = p.rho()
        print(f"  sensitivity {sensitivity}: rho {rho:.2f}")
        for name, trace in (
            ("cutting_plane", cutting_plane(p, p.mean, k_last)),
            ("ogd", ogd(p, p.mean, k_last)),
        ):
            weights, models = trace.output()
            mixture = curve(trace, [trace.deployments])[0]
            center = weights @ models
            miss = center - p.mean(center)
            rows.append(
                {
                    "sensitivity": float(sensitivity),
                    "rho": rho,
                    "method": name,
                    "deployments": trace.deployments,
                    "mixture_gap": mixture["gap"],
                    "mixture_evi_gap": mixture["evi_gap"],
                    "mixture_eta_rms": mixture["eta_rms"],
                    "support": mixture["support"],
                    # How far apart the mixture's models are: RMS minutes from their mean.
                    "spread": float(
                        np.sqrt(weights @ np.sum((models - center) ** 2, axis=1) / p.d)
                    ),
                    "mean_gap": p.gap([1.0], [center]),
                    "mean_eta_rms": float(np.sqrt(np.mean(miss**2))),
                }
            )
    save("derandomize.csv", rows)


def dimension() -> None:
    """Deployments to a target against the number of routes d (exact observations)."""
    if ex.region is ex.MANHATTAN:
        dimension_manhattan()
        return
    city = calibrate.midtown(HOUR, sensitivity=1.0)
    net = city.net
    rows: list[dict[str, object]] = []
    for d in (6, 12, 24, 36, 48, 61):
        # Every (61 / d)-th route, which keeps avenues and streets in proportion.
        keep = np.unique(np.linspace(0, len(net.capacity) - 1, d).round().astype(int))
        group = net.group[keep]
        demand = np.array(
            [city.load[g] * net.capacity[keep][group == g].sum() for g in (0, 1)]
        )
        p = Problem.of(
            replace(
                net,
                free_flow=net.free_flow[keep],
                capacity=net.capacity[keep],
                group=group,
                demand=demand,
            )
        )
        budgets = {"cutting_plane": 40 + 16 * len(keep), "ogd": 3000}
        for name, deployments in budgets.items():
            # Every k for the cutting plane (its gap drops in steps); OGD's is smooth.
            ks = grid(deployments, dense=20 if name == "ogd" else deployments)
            found = curve(METHODS[name](p, p.mean, deployments), ks)
            for target in (0.1, 0.01, 0.001):
                rows.append(
                    {
                        "d": len(keep),
                        "rho": p.rho(),
                        "method": name,
                        "target": target,
                        "deployments": reached(found, target),
                    }
                )
        print(f"  d = {len(keep)}")
    save("dimension.csv", rows)


def dimension_manhattan() -> None:
    """Deployments to a target against the number of corridors d, by corridor size."""
    rows: list[dict[str, object]] = []
    sizes = ((10.0, 8.0), (8.0, 6.0), (6.0, 5.0), (4.0, 4.0), (3.0, 3.0), (2.5, 2.0))
    for band_km, major_km in sizes:
        p = Problem.of(manhattan.calibrated(HOUR, 4.0, band_km, major_km), ex.NOISE)
        rho = p.rho()
        budgets = {"cutting_plane": 60 + 12 * p.d, "ogd": 3000}
        for name, deployments in budgets.items():
            step = 2 if name == "cutting_plane" else 10
            if ex.region is ex.MANHATTAN:
                step = 10
            ks = grid(deployments, dense=20, step=step)
            found = curve(METHODS[name](p, p.mean, deployments), ks)
            for target in (0.1, 0.01, 0.001):
                rows.append(
                    {
                        "d": p.d,
                        "band_km": band_km,
                        "major_km": major_km,
                        "rho": rho,
                        "method": name,
                        "target": target,
                        "deployments": reached(found, target),
                    }
                )
        print(f"  d = {p.d}, rho {rho:.2f}")
    save("dimension.csv", rows)


def mapreduce(
    runner: str | None,
    deployments: int | None,
    methods: Sequence[str] = (),
    label: str | None = None,
) -> None:
    """Every deployment as a MapReduce job (the verified reducer, `jobs.verified`), timed."""
    p = problem(HOUR, 4.0 if ex.region is ex.MANHATTAN else 1.0)
    rows: list[dict[str, object]] = []
    budget = ex.region.mapreduce
    with tempfile.TemporaryDirectory() as tmp:
        for name, method in METHODS.items():
            if methods and name not in methods:
                continue
            k = deployments or budget[name]
            observe = Deployments(p, TRIPS, Path(tmp) / name, runner, seed=0)
            start = time.perf_counter()
            trace = method(p, observe, k)
            wall = time.perf_counter() - start
            last = curve(trace, [trace.deployments])[0]
            job = sum(row["seconds"] for row in observe.log)
            rows.append(
                {
                    "method": name,
                    "runner": runner or "inline",
                    "deployments": trace.deployments,
                    "trips_per_deployment": TRIPS,
                    "trips_total": TRIPS * trace.deployments,
                    "job_seconds": job,
                    "seconds_per_job": job / trace.deployments,
                    "wall_seconds": wall,
                    "gap": last["gap"],
                    "eta_rms": last["eta_rms"],
                }
            )
            print(
                f"  {name}: {trace.deployments} jobs, {job / trace.deployments:.2f} s each, "
                f"gap {last['gap']:.3g}"
            )
    suffix = label or ("" if runner in (None, "inline") else runner)
    if methods and not label:
        suffix += "_" + "+".join(methods)
    save(f"mapreduce_runs{'_' + suffix if suffix else ''}.csv", rows)


def main(argv: Sequence[str] | None = None) -> None:
    experiments: dict[str, Callable[[], None]] = {
        "hours": hours,
        "targets": targets,
        "samples": samples,
        "derandomize": derandomize,
        "dimension": dimension,
    }
    parser = argparse.ArgumentParser(prog="python3 -m experiments")
    parser.add_argument(
        "names", nargs="*", help=f"any of: {', '.join([*experiments, 'mapreduce'])}"
    )
    parser.add_argument("--runner", default=None, help="mapreduce: inline or hadoop")
    parser.add_argument(
        "--deployments", type=int, default=None, help="mapreduce: jobs per method"
    )
    parser.add_argument("--region", choices=["midtown", "manhattan"], default="midtown")
    parser.add_argument(
        "--methods", nargs="*", default=(), help="mapreduce: only these (default: all)"
    )
    parser.add_argument(
        "--label", default=None, help="mapreduce: names the output file"
    )
    args = parser.parse_args(argv)
    ex.region = ex.MANHATTAN if args.region == "manhattan" else ex.MIDTOWN
    if not calibrate.available():
        parser.error("results/ has no calibration tables: run the ingest steps first")
    for name in args.names or [*experiments, "mapreduce"]:
        print(name)
        start = time.perf_counter()
        if name == "mapreduce":
            mapreduce(args.runner, args.deployments, args.methods, args.label)
        else:
            experiments[name]()
        print(f"  {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
