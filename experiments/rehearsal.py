"""The 2-hour rehearsal: the cluster run's pipeline on two months, on one machine.

    python3 -m experiments.rehearsal run                    # everything, about 2 hours
    python3 -m experiments.rehearsal run --engine yarn      # grid units as one YARN job
    python3 -m experiments.rehearsal specs > specs.jsonl    # the grid units only
    python3 -m experiments.rehearsal run --quick            # minutes: a smoke test

Stages (each timed in the manifest):

0. **Gates.** The working tree must be clean (the commit is the record of what
   ran); `scripts/build.sh` (every gate, proofs included) runs where it exists,
   else `scripts/check.sh` (the study's checks), and its log is kept with a checksum.
1. **Inputs.** Each month's demand table and calibration (`ingest.months`,
   downloading the month's TLC trips if missing); checksums of every input.
2. **Networks.** Each (month, hour) network is built once, so its path cache is
   ready before the units start.
3. **Grid.** `experiments.grid` units on the monthly networks: RQ1 gap curves
   (each method, sampled seeds and exact) and RQ3 derandomization, per month,
   hour and sensitivity. `--engine local` runs them in a process pool;
   `--engine yarn` as `jobs/experiment_grid.py` on the single-node YARN (the
   cluster's command, one unit per map task).
4. **MapReduce runs.** At the evening peak of each month, each method with every
   deployment a real verified job (`jobs.verified`: `route_job` on YARN with
   `--engine yarn`, in subprocesses otherwise), next to the same method on
   in-memory samples for comparison.
5. **Tables and manifest.** `experiments.grid.combine` into the run's folder,
   plus `mapreduce_runs.csv` and `manifest.json`: commit, gate log checksum,
   fingerprints of the proved core (and of the spec, where it is in the repo),
   input checksums, settings, seeds, machine, stage times.

Output: `results/rehearsal/<run id>/` (the run id is the UTC start time).
Every figure made from a run names its manifest.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import experiments as ex
from experiments import TRIPS, curve, sampled
from experiments.__main__ import METHODS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "rehearsal"

MONTHS = ("2024-12", "2025-02")  # either side of congestion pricing (Jan 5, 2025)
HOURS = (3, 8, 17)  # night, morning peak, evening peak (weekday)
SENSITIVITIES = (1.0, 4.0)
SEEDS = (0, 1, 2)
DERANDOMIZE = (1.0, 4.0, 16.0)
MAPREDUCE = {"retrain": 30, "ogd": 100, "cutting_plane": 100}  # deployments per run
MAPREDUCE_HOUR = 17
MAPREDUCE_SENSITIVITY = 4.0

CORE_FILES = ["core/Cargo.toml", "core/Cargo.lock", "core/src/lib.rs"]
SPEC_FILES = [  # in the verification repository only
    "lakefile.toml",
    "spec/SPEC.md",
    "spec/Spec.lean",
    "spec/Spec/Environment.lean",
    "spec/Spec/Algorithm.lean",
    "spec/Spec/Theorems.lean",
    "spec/Spec/V2.lean",
    "spec/Spec/V2/Deployment.lean",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


# Units


def specs(
    months=MONTHS,
    hours=HOURS,
    sensitivities=SENSITIVITIES,
    seeds=SEEDS,
    derandomize=DERANDOMIZE,
) -> list[dict[str, object]]:
    """The grid units: RQ1 gap curves and RQ3 derandomization on each monthly network."""
    out: list[dict[str, object]] = []
    for month in months:
        for hour in hours:
            where = {"region": "manhattan", "month": month, "hour": hour}
            for s in sensitivities:
                for name in METHODS:
                    for seed in [*map(str, seeds), "exact"]:
                        trips = 0 if seed == "exact" else TRIPS
                        out.append(
                            {
                                "exp": "targets",
                                **where,
                                "s": s,
                                "trips": trips,
                                "method": name,
                                "seed": seed,
                            }
                        )
            for s in derandomize:
                for name in ("cutting_plane", "ogd"):
                    out.append(
                        {"exp": "derandomize", **where, "s": float(s), "method": name}
                    )
    return out


def _unit(spec: dict[str, object]) -> tuple[dict[str, object], list, float, str | None]:
    """One unit in a worker process: (spec, rows, seconds, error)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import experiments.grid as grid

    ex.region = ex.MANHATTAN
    start = time.perf_counter()
    try:
        rows = grid.run(spec)
        return spec, rows, time.perf_counter() - start, None
    except Exception as e:  # noqa: BLE001 - one failed unit is recorded, not fatal
        return spec, [], time.perf_counter() - start, f"{type(e).__name__}: {e}"


def run_local(
    units: list[dict[str, object]], workers: int, out: Path
) -> dict[str, object]:
    rows_path, log_path = out / "grid_rows.jsonl", out / "units.jsonl"
    failed = 0

    # Longest first, so the stragglers start early (measured on Nov 28, Manhattan,
    # 1,500 deployments: cutting plane exact ~10 min, cutting plane ~3 min, the rest ~1.5 min).
    def cost(u: dict[str, object]) -> int:
        if u.get("method") == "cutting_plane":
            return 0 if u.get("seed") == "exact" else 1
        return 2

    units = sorted(units, key=cost)

    with (
        rows_path.open("w") as rows_file,
        log_path.open("w") as log,
        multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool,
    ):
        for done, (spec, rows, seconds, error) in enumerate(
            pool.imap_unordered(_unit, units), 1
        ):
            for table, row in rows:
                rows_file.write(json.dumps([table, row]) + "\n")
            log.write(
                json.dumps({"spec": spec, "seconds": round(seconds, 1), "error": error})
                + "\n"
            )
            rows_file.flush()
            log.flush()
            failed += error is not None
            print(
                f"  {done}/{len(units)} units ({seconds:.0f} s{', FAILED' if error else ''})",
                flush=True,
            )
    return {"units": len(units), "failed": failed}


def run_yarn(
    units: list[dict[str, object]], workers: int, out: Path
) -> dict[str, object]:
    """The grid as `jobs/experiment_grid.py` on YARN, the cluster's command."""
    stage = Path(
        tempfile.mkdtemp(prefix="rehearsal-")
    )  # Hadoop needs paths without spaces
    archive = stage / "repo.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in git("ls-files").splitlines():
            if name.startswith(("results/rehearsal/", "report/", "notebooks/")):
                continue
            tar.add(ROOT / name, arcname=name)
    spec_file = stage / "specs.jsonl"
    spec_file.write_text("".join(json.dumps(u) + "\n" for u in units))
    shutil.copytree(
        ROOT / "jobs", stage / "jobs", ignore=shutil.ignore_patterns("__pycache__")
    )
    hdfs = f"traffic/rehearsal/{out.name}"
    raw = os.environ.get("TRAFFIC_RAW", str(ROOT / "data" / "raw"))
    subprocess.run(
        ["hadoop", "fs", "-rm", "-r", "-f", "-skipTrash", hdfs], capture_output=True
    )
    cmd = [
        sys.executable,
        str(stage / "jobs" / "experiment_grid.py"),
        "-r", "hadoop", "--python-bin", sys.executable,
        "--archive", f"{archive}#repo",
        "--cmdenv", f"TRAFFIC_RAW={raw}",  # single node: the workers share this disk
        "--cmdenv", "OMP_NUM_THREADS=1",
        "--jobconf", f"mapreduce.job.running.map.limit={workers}",
        "--output-dir", f"hdfs:///user/{os.environ.get('USER', 'user')}/{hdfs}",
        str(spec_file),
    ]  # fmt: skip
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    text = subprocess.run(
        ["hadoop", "fs", "-cat", f"{hdfs}/part-*"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (out / "grid_rows.jsonl").write_text(text)
    shutil.rmtree(stage, ignore_errors=True)
    return {
        "units": len(units),
        "failed": None,
        "job_seconds": round(time.perf_counter() - start, 1),
    }


def _network(args: tuple[str, int]) -> tuple[str, int, int, float, float]:
    """Build one (month, hour) network in a worker, so its path cache is ready."""
    month, hour = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ex.region = ex.MANHATTAN
    start = time.perf_counter()
    p = ex.problem(hour, 1.0, month)
    return month, hour, p.d, p.rho(), time.perf_counter() - start


# MapReduce-backed runs


def _mapreduce_run(args: tuple[str, str, int, str]) -> dict[str, object]:
    """One method at one month's evening peak, every deployment a verified job."""
    month, name, k, runner = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from jobs.deployments import Deployments

    ex.region = ex.MANHATTAN
    p = ex.problem(MAPREDUCE_HOUR, MAPREDUCE_SENSITIVITY, month)
    method = METHODS[name]
    with tempfile.TemporaryDirectory(prefix="mapreduce-") as tmp:
        observe = Deployments(p, TRIPS, Path(tmp), runner, seed=0)
        start = time.perf_counter()
        trace = method(p, observe, k)
        wall = time.perf_counter() - start
    last = curve(trace, [trace.deployments])[0]
    memory = curve(method(p, sampled(p, TRIPS, 0), k), [k])[0]
    job = sum(row["seconds"] for row in observe.log)
    return {
        "month": month,
        "hour": MAPREDUCE_HOUR,
        "sensitivity": MAPREDUCE_SENSITIVITY,
        "rho": p.rho(),
        "method": name,
        "runner": runner,
        "deployments": trace.deployments,
        "trips_per_deployment": TRIPS,
        "job_seconds": round(job, 1),
        "seconds_per_job": round(job / trace.deployments, 3),
        "wall_seconds": round(wall, 1),
        "gap": last["gap"],
        "eta_rms": last["eta_rms"],
        "gap_in_memory": memory["gap"],
        "eta_rms_in_memory": memory["eta_rms"],
    }


def run_mapreduce(
    months, budgets: dict[str, int], runner: str, out: Path
) -> list[dict[str, object]]:
    jobs = [(m, name, k, runner) for m in months for name, k in budgets.items()]
    with multiprocessing.get_context("spawn").Pool(
        len(jobs), maxtasksperchild=1
    ) as pool:
        rows = []
        for row in pool.imap_unordered(_mapreduce_run, jobs):
            rows.append(row)
            print(
                f"  {row['month']} {row['method']}: {row['deployments']} jobs, "
                f"{row['seconds_per_job']} s each, gap {row['gap']:.3g} "
                f"(in memory {row['gap_in_memory']:.3g})",
                flush=True,
            )
    rows.sort(key=lambda r: (r["month"], r["method"]))
    with (out / "mapreduce_runs.csv").open("w") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows:
            f.write(
                ",".join(
                    f"{v:.6g}" if isinstance(v, float) else str(v) for v in r.values()
                )
                + "\n"
            )
    return rows


# The run


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["run", "specs"])
    parser.add_argument("--engine", choices=["local", "yarn"], default="local")
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2)
    )
    parser.add_argument("--months", nargs="+", default=list(MONTHS))
    parser.add_argument("--hours", nargs="+", type=int, default=list(HOURS))
    parser.add_argument(
        "--sensitivities", nargs="+", type=float, default=list(SENSITIVITIES)
    )
    parser.add_argument(
        "--seeds", type=int, default=len(SEEDS), help="sampled seeds per curve"
    )
    parser.add_argument(
        "--skip-gates", action="store_true", help="for trying the script only"
    )
    parser.add_argument(
        "--allow-dirty", action="store_true", help="for trying the script only"
    )
    parser.add_argument(
        "--quick", action="store_true", help="a tiny run that checks the pipeline"
    )
    args = parser.parse_args()

    months, hours, sens, seeds = (
        args.months,
        args.hours,
        args.sensitivities,
        tuple(range(args.seeds)),
    )
    budgets, derandomize = dict(MAPREDUCE), DERANDOMIZE
    if args.quick:
        hours, sens, seeds, derandomize = [MAPREDUCE_HOUR], [1.0], (), ()
        budgets = {"retrain": 3, "ogd": 3, "cutting_plane": 3}
    units = specs(months, hours, sens, seeds, derandomize)
    if args.quick:
        units = [
            {**u, "deployments": 40}
            for u in units
            if u.get("seed") == "exact" and u["method"] != "cutting_plane"
        ]
    if args.action == "specs":
        for u in units:
            print(json.dumps(u))
        return

    started = datetime.now(UTC)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + ("-quick" if args.quick else "")
    out = OUT / run_id
    out.mkdir(parents=True)
    dirty = bool(git("status", "--porcelain"))
    if dirty and not args.allow_dirty:
        sys.exit(
            "the working tree has changes: commit them first (the commit is the record)"
        )
    times: dict[str, float] = {}
    manifest: dict[str, object] = {
        "run_id": run_id,
        "started": started.isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": dirty,
        "settings": {
            "engine": args.engine,
            "workers": args.workers,
            "months": months,
            "hours": hours,
            "sensitivities": sens,
            "seeds": list(seeds),
            "derandomize": list(derandomize),
            "trips_per_deployment": TRIPS,
            "deployments": (
                {"all": 40}
                if args.quick
                else {
                    "sampled": ex.MANHATTAN.deployments,
                    "exact": ex.MANHATTAN.exact_deployments,
                }
            ),
            "mapreduce": {
                "hour": MAPREDUCE_HOUR,
                "sensitivity": MAPREDUCE_SENSITIVITY,
                "deployments": budgets,
            },
            "quick": args.quick,
        },
        "machine": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "core_sha256": {f: sha256(ROOT / f) for f in CORE_FILES},
        "spec_sha256": {f: sha256(ROOT / f) for f in SPEC_FILES if (ROOT / f).exists()},
        "stage_seconds": times,
    }

    def save() -> None:
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def stage(name: str):
        print(f"[{name}]", flush=True)
        times[name] = -time.perf_counter()

    def done(name: str) -> None:
        times[name] = round(times[name] + time.perf_counter(), 1)
        save()

    stage("gates")
    if args.skip_gates:
        manifest["gates"] = "skipped"
    else:
        log = out / "gates.log"
        gates = ROOT / "scripts" / "build.sh"
        if not gates.exists():
            gates = ROOT / "scripts" / "check.sh"
        manifest["gates_script"] = str(gates.relative_to(ROOT))
        with log.open("w") as f:
            code = subprocess.run(
                [str(gates)],
                cwd=ROOT,
                stdout=f,
                stderr=subprocess.STDOUT,
            ).returncode
        manifest["gates"] = {"exit": code, "log_sha256": sha256(log)}
        if code != 0:
            save()
            sys.exit(f"gates failed: see {log}")
    done("gates")

    stage("inputs")
    from sim import manhattan

    missing = [m for m in months if not manhattan.calibration_path(m).exists()]
    if missing:
        subprocess.run(
            [sys.executable, "-m", "ingest.months", *missing], cwd=ROOT, check=True
        )
    inputs = [manhattan.LINKS, manhattan.ZONE_NODES]
    for m in months:
        inputs += [manhattan.demand_path(m), manhattan.calibration_path(m)]
    manifest["inputs_sha256"] = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
    done("inputs")

    stage("networks")
    # In parallel: a path cache that has to be rebuilt can take from 2 to 40 minutes.
    nets = [(m, h) for m in months for h in sorted({*hours, MAPREDUCE_HOUR})]
    with multiprocessing.get_context("spawn").Pool(len(nets)) as pool:
        manifest["networks"] = []
        for m, h, d, rho, seconds in pool.imap_unordered(_network, nets):
            manifest["networks"].append(
                {"month": m, "hour": h, "corridors": d, "rho_s1": round(rho, 4)}
            )
            print(
                f"  {m} {h:02d}h: {d} corridors, rho at sensitivity 1 = {rho:.3f} ({seconds:.0f} s)",
                flush=True,
            )
    done("networks")

    stage("grid")
    print(f"  {len(units)} units on {args.workers} workers ({args.engine})", flush=True)
    grid_run = run_yarn if args.engine == "yarn" else run_local
    manifest["grid"] = grid_run(units, args.workers, out)
    done("grid")

    stage("mapreduce")
    runner = "hadoop" if args.engine == "yarn" else "inline"
    run_mapreduce(months, budgets, runner, out)
    done("mapreduce")

    stage("tables")
    import experiments.grid as grid

    grid.combine((out / "grid_rows.jsonl").read_text().splitlines(), out)
    done("tables")
    manifest["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    save()
    print(f"done: {out.relative_to(ROOT)} ({sum(times.values()) / 60:.0f} min)")


if __name__ == "__main__":
    main()
