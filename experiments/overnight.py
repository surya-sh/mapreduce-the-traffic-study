"""The overnight run on the course's Dataproc cluster: every month of 2024-2025.

Run on the cluster's master node from an unpacked bundle (`scripts/cluster-bundle.sh`):

    nohup python3 -m experiments.overnight all > overnight.log 2>&1 &
    python3 -m experiments.overnight demand          # or one stage at a time
    python3 -m experiments.overnight status

Stages (each skips work already done, so a stage can be rerun after a failure):

1. **demand**: each month's demand table, `jobs.od_demand` on YARN over the
   month's taxi and Uber/Lyft trips already on HDFS (`ingest.history`), the
   same job `ingest.months` runs over downloaded trips. `--parallel` months
   at once.
2. **calibrate**: each month's calibration (`sim.manhattan.calibrate`) and its
   networks' path caches for `--hours`, in `--workers` processes on the
   master (which other users share: keep it modest).
3. **grid**: the rehearsal's experiments (`experiments.rehearsal.specs`) on
   every (month, hour) network, one `jobs/experiment_grid.py` YARN job per
   month (`--grid-parallel` at once, sharing `--limit` map slots), one unit
   per map task. Each month's code, tables and path caches ship in its own
   archive; its rows are saved in `grid/<month>.jsonl` when its job succeeds.
4. **mapreduce**: for `--mapreduce-months`, each method at the evening peak
   with every deployment a verified `route_job` Hadoop Streaming job
   (`ROUTE_JOB_BIN`, built on the master with `cargo build --release`). Each
   (month, method) runs as its own process (`--mapreduce-parallel` at once)
   and is saved in `mapreduce/<month>_<method>.json` when it ends.

On the shared master processes have been killed from outside (hadoop clients
with exit 9, a grid job "killed by user yarn"), so each month's grid job and
each MapReduce run is retried up to 3 times, every attempt's log is kept
under `grid/logs/` and `mapreduce/logs/` with its exit code, and a rerun of a
stage redoes only what is missing.

Output: `results/overnight/<run id>/`, the grid's tables, `mapreduce_runs.csv`
and `manifest.json` (bundle commit, settings, inputs' checksums, stage times).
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
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import experiments as ex
from experiments import rehearsal
from jobs import yarn

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "overnight"
HISTORY = (
    "traffic/history"  # ingest.history's HDFS layout: <kind>/<kind>_<month>.tsv.gz
)


def months(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def log(msg: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')} {msg}", flush=True)


# 1. Demand tables


def _hdfs_user() -> str:
    return f"hdfs:///user/{os.environ.get('USER', '')}"


def _demand(month: str) -> str:
    import jobs
    from ingest.demand import write_table
    from jobs.od_demand import ODDemand
    from sim import manhattan

    out_path = manhattan.demand_path(month)
    if out_path.exists():
        return f"{month}: have the table"
    inputs = [
        f"{_hdfs_user()}/{HISTORY}/{k}/{k}_{month}.tsv.gz" for k in ("yellow", "fhvhv")
    ]
    # On the shared master the `hadoop jar` client has died (exit 9) while its job
    # succeeded; a month's job is cheap to rerun, so try a few times.
    for attempt in range(3):
        try:
            out = jobs.run(ODDemand, inputs, "hadoop")
            break
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return f"{month}: FAILED after 3 attempts ({type(e).__name__})"
            time.sleep(60)
    write_table(out.rows, out_path)
    read = sum(out.counters.values())
    (manhattan.MONTHS / f"od_demand_run_{month}.json").write_text(
        json.dumps(
            {
                "month": month,
                "kinds": ["yellow", "fhvhv"],
                "inputs": inputs,
                "runner": out.runner,
                "seconds": round(out.seconds, 1),
                "trips_read": read,
                "counters": dict(sorted(out.counters.items())),
                "rows": len(out.rows),
            },
            indent=2,
        )
        + "\n"
    )
    return f"{month}: {read:,} trips read, {out.counters.get('kept', 0):,} kept, {out.seconds:.0f} s"


def demand(ms: list[str], parallel: int) -> None:
    with ThreadPoolExecutor(parallel) as pool:  # each thread only waits on its YARN job
        for line in pool.map(_demand, ms):
            log(f"  demand {line}")


# 2. Calibration and path caches


def _calibrate(args: tuple[str, tuple[int, ...]]) -> str:
    month, hours = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from sim import manhattan

    start = time.perf_counter()
    try:
        if not manhattan.calibration_path(month).exists():
            manhattan.calibrate(17, "weekday", month)
        ex.region = ex.MANHATTAN
        rhos = [f"{h:02d}h rho {ex.problem(h, 1.0, month).rho():.3f}" for h in hours]
    except Exception as e:  # noqa: BLE001 - one month must not stop the others
        manhattan.calibration_path(month).unlink(missing_ok=True)  # so grid skips it
        return f"{month}: FAILED ({type(e).__name__}: {e})"
    return f"{month}: {', '.join(rhos)} ({time.perf_counter() - start:.0f} s)"


def calibrate(ms: list[str], hours: list[int], workers: int) -> None:
    from sim import manhattan

    missing = [m for m in ms if not manhattan.demand_path(m).exists()]
    if missing:
        log(f"  calibrate: skipping months without a demand table: {' '.join(missing)}")
    jobs = [(m, tuple(hours)) for m in ms if m not in missing]
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(_calibrate, jobs):
            log(f"  calibrate {line}")


# 3. The grid on YARN


def _archive(stage: Path, ms: list[str], hours: list[int]) -> Path:
    """The code, the tables and the networks' path caches, as the workers' `repo/`."""
    from ingest import raw_dir
    from sim import manhattan

    archive = stage / "repo.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for top in (
            "experiments",
            "ingest",
            "jobs",
            "sim",
            "results/manhattan",
            "conftest.py",
        ):
            tar.add(
                ROOT / top,
                arcname=top,
                filter=lambda t: None if "__pycache__" in t.name else t,
            )
        for name in (
            "manhattan_links.geojson",
            "manhattan_zone_nodes.json",
            "od_demand.csv.gz",
        ):
            tar.add(ROOT / "results" / name, arcname=f"results/{name}")
        cache = raw_dir() / "cache"
        for m in ms:
            for h in hours:
                name = f"manhattan_paths_weekday_{h:02d}_a{manhattan.ACCESS}_p{manhattan.PATHS}_{m}.json"
                # The mapper sets TRAFFIC_RAW to repo/data/raw, so the caches go there.
                tar.add(cache / name, arcname=f"data/raw/cache/{name}")
    return archive


def _attempt_reason(log_path: Path, code: int) -> str:
    """Why an attempt failed, from its exit code and the job's own diagnostics."""
    why = f"exit {code}" + (f" (signal {-code})" if code < 0 else "")
    try:
        lines = log_path.read_text(errors="replace").splitlines()
    except OSError:
        return why
    said = [ln.strip() for ln in lines if "failed with state" in ln or "was killed by" in ln]
    return f"{why}; {said[-1][:160]}" if said else why


def split_slow(units: list[dict], n: int) -> list[dict]:
    """OGD and cutting-plane gap curves as n units each (`experiments.grid.split`).

    Scoring a run's checkpoints is what takes the time, so each of the n reruns the method
    and scores every n-th checkpoint; `combine` sorts the curve back together. At 4,000
    deployments and sensitivity 8 or more such a unit took over 30 minutes on the cluster.
    """
    from experiments import grid as g

    if n <= 1:
        return units
    return [
        part
        for u in units
        for part in (
            g.split(u, n)
            if u.get("exp") == "targets" and u.get("method") != "retrain"
            else [u]
        )
    ]


def parts(units: list[dict], chunk: int) -> list[list[dict]]:
    """A month's units split into jobs of at most `chunk` (0: one job for the month).

    Something on the cluster kills a YARN job about 37 minutes in ("killed by user yarn",
    Nov 28 and Dec 10); a part no larger than its map slots runs in one wave, well inside that.
    """
    if chunk <= 0 or len(units) <= chunk:
        return [units]
    return [units[i : i + chunk] for i in range(0, len(units), chunk)]


def _grid_job(
    name: str,
    units: list[dict],
    stage: Path,
    archive: Path,
    limit: int,
    out: Path,
    attempts: int,
) -> tuple[list[str] | None, int]:
    """One YARN job over `units`, retried: its output rows, or None, and the last attempt."""
    spec_file = stage / f"specs_{name}.jsonl"
    spec_file.write_text("".join(json.dumps(u) + "\n" for u in units))
    hdfs = f"traffic/overnight/{out.name}/grid/{name}"
    logs = out / "grid" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        subprocess.run(
            ["hadoop", "fs", "-rm", "-r", "-f", "-skipTrash", hdfs], capture_output=True
        )
        job_log = logs / f"{name}_{attempt}.log"
        with job_log.open("w") as f:
            code = subprocess.run(
                [
                    sys.executable, str(stage / "jobs" / "experiment_grid.py"),
                    "-r", "hadoop", "--python-bin", sys.executable,
                    "--archive", f"{archive}#repo",
                    "--cmdenv", "OMP_NUM_THREADS=1",
                    "--jobconf", f"mapreduce.job.running.map.limit={limit}",
                    "--jobconf", "mapreduce.map.maxattempts=3",
                    "--output-dir", f"{_hdfs_user()}/{hdfs}",
                    str(spec_file),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
            ).returncode  # fmt: skip
        # The client is often killed (exit 9) while its job runs on: wait for YARN to
        # finish what it submitted before looking at the output, never resubmit over it.
        waited = {}
        if code != 0:
            waited = yarn.wait_all(job_log.read_text(errors="replace"))
        ok = subprocess.run(["hadoop", "fs", "-test", "-e", f"{hdfs}/_SUCCESS"]).returncode == 0
        if ok:
            if waited:
                log(f"  grid {name}: client died ({_attempt_reason(job_log, code)}), "
                    f"job finished anyway: {waited}")
            text = subprocess.run(
                ["hadoop", "fs", "-cat", f"{hdfs}/part-*"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            return [line for line in text.splitlines() if line.strip()], attempt
        log(
            f"  grid {name}: attempt {attempt} failed: {_attempt_reason(job_log, code)}"
            + (f"; YARN: {waited}" if waited else "")
        )
        if attempt < attempts:
            time.sleep(60)
    return None, attempts


def _save(path: Path, rows: list[str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(r + "\n" for r in rows))
    tmp.rename(path)


def _grid_month(
    month: str,
    hours: list[int],
    sens: list[float],
    seeds: int,
    limit: int,
    out: Path,
    deployments: int | None,
    chunk: int = 0,
    unit_parts: int = 1,
    attempts: int = 3,
) -> str:
    """One month's units as YARN jobs (one, or parts of at most `chunk`), each retried and
    saved as soon as it succeeds; the month's rows are saved once every part has its rows."""
    rows_path = out / "grid" / f"{month}.jsonl"
    if rows_path.exists():
        return f"{month}: have its rows"
    units = rehearsal.specs([month], hours, sens, tuple(range(seeds)), rehearsal.DERANDOMIZE)
    if deployments:  # for trying the pipeline at small scale
        units = [{**u, "deployments": deployments} for u in units]
    units = split_slow(units, unit_parts)
    split = parts(units, chunk)
    part_dir = out / "grid" / "parts"
    part_path = (
        (lambda i: rows_path)
        if len(split) == 1
        else (lambda i: part_dir / f"{month}.p{i:02d}of{len(split):02d}.jsonl")
    )
    part_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f"overnight-{month}-"))
    try:
        archive = _archive(stage, [month], hours)
        # Hadoop cannot upload from a path with spaces; run the job script from the stage.
        shutil.copytree(
            ROOT / "jobs", stage / "jobs", ignore=shutil.ignore_patterns("__pycache__")
        )
        start = time.perf_counter()
        tries = []
        for i, part in enumerate(split):
            path = part_path(i)
            if path.exists():
                continue
            name = month if len(split) == 1 else path.stem
            rows, attempt = _grid_job(name, part, stage, archive, limit, out, attempts)
            if rows is None:
                return f"{month}: FAILED ({name}) after {attempts} attempts"
            _save(path, rows)
            tries.append(attempt)
        if len(split) > 1:
            _save(
                rows_path,
                [
                    line
                    for i in range(len(split))
                    for line in part_path(i).read_text().splitlines()
                    if line.strip()
                ],
            )
        n = sum(1 for line in rows_path.read_text().splitlines() if line.strip())
        return (
            f"{month}: {len(units)} units in {len(split)} job(s), {n} rows, "
            f"{time.perf_counter() - start:.0f} s, attempts {tries or 'none needed'}"
        )
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def grid(
    ms: list[str],
    hours: list[int],
    sens: list[float],
    seeds: int,
    limit: int,
    out: Path,
    deployments: int | None = None,
    parallel: int = 2,
    chunk: int = 0,
    unit_parts: int = 1,
) -> dict:
    """YARN jobs per month (one, or parts of at most `chunk` units), `parallel` months at
    once sharing `limit` map slots.

    A kill (YARN's or the master's) costs one month's attempt, not the night: each month
    is retried, and a rerun skips months whose rows are saved in `out/grid/`.
    """
    from sim import manhattan

    skipped = [m for m in ms if not manhattan.calibration_path(m).exists()]
    if skipped:
        log(f"  grid: skipping months not calibrated: {' '.join(skipped)}")
    ms = [m for m in ms if m not in skipped]
    (out / "grid").mkdir(parents=True, exist_ok=True)
    per_job = max(1, limit // parallel)
    log(f"  {len(ms)} months, {parallel} jobs at once, at most {per_job} tasks each")
    start = time.perf_counter()
    with ThreadPoolExecutor(parallel) as pool:  # each thread only waits on its YARN job
        for line in pool.map(
            lambda m: _grid_month(
                m, hours, sens, seeds, per_job, out, deployments, chunk, unit_parts
            ),
            ms,
        ):
            log(f"  grid {line}")
    have = [m for m in ms if (out / "grid" / f"{m}.jsonl").exists()]
    rows = [
        line
        for m in have
        for line in (out / "grid" / f"{m}.jsonl").read_text().splitlines()
        if line.strip()
    ]
    (out / "grid_rows.jsonl").write_text("".join(r + "\n" for r in rows))
    if rows:
        import experiments.grid as g

        g.combine(rows, out)
    failed = [m for m in ms if m not in have]
    if failed:
        log(f"  grid: FAILED months (rerun the stage to retry): {' '.join(failed)}")
    return {
        "months": have,
        "failed_months": failed,
        "skipped_months": skipped,
        "rows": len(rows),
        "seconds": round(time.perf_counter() - start, 1),
    }


# 4. Verified MapReduce runs


def _mapreduce_one(job: tuple[str, str, int], out: Path, attempts: int = 3) -> str:
    """One (month, method) run in its own process, retried; its row saved when it ends.

    A worker of a multiprocessing pool that is killed takes its task with it and the pool
    waits forever (what hung the first overnight run); a plain subprocess reports its exit.
    """
    month, name, k = job
    result = out / "mapreduce" / f"{month}_{name}.json"
    if result.exists():
        return f"{month} {name}: have it"
    logs = out / "mapreduce" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        run_log = logs / f"{month}_{name}_{attempt}.log"
        with run_log.open("w") as f:
            code = subprocess.run(
                [
                    sys.executable, "-m", "experiments.overnight", "mapreduce-one",
                    "--month", month, "--method", name, "--budget", str(k),
                    "--result", str(result),
                ],
                cwd=ROOT,
                stdout=f,
                stderr=subprocess.STDOUT,
            ).returncode  # fmt: skip
        if code == 0 and result.exists():
            row = json.loads(result.read_text())
            return (
                f"{month} {name}: {row['deployments']} jobs, {row['seconds_per_job']} s each, "
                f"gap {row['gap']:.3g} (in memory {row['gap_in_memory']:.3g}), attempt {attempt}"
            )
        tail = run_log.read_text(errors="replace").strip().splitlines()[-1:] or [""]
        log(
            f"  mapreduce {month} {name}: attempt {attempt} failed: exit {code}"
            + (f" (signal {-code})" if code < 0 else "")
            + f"; {tail[0][:160]}"
        )
        if attempt < attempts:
            time.sleep(60)
    return f"{month} {name}: FAILED after {attempts} attempts"


def write_runs(rows: list[dict], path: Path) -> None:
    rows = sorted(rows, key=lambda r: (r["month"], r["method"]))
    with path.open("w") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows:
            f.write(
                ",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r.values())
                + "\n"
            )


def mapreduce(ms: list[str], out: Path, parallel: int = 6) -> dict:
    """Each (month, method) as its own retried process, `parallel` at once; rerun to resume."""
    if "ROUTE_JOB_BIN" not in os.environ:
        sys.exit(
            "set ROUTE_JOB_BIN to a route_job built on this machine (cargo build --release)"
        )
    (out / "mapreduce").mkdir(parents=True, exist_ok=True)
    jobs = [(m, name, k) for m in ms for name, k in rehearsal.MAPREDUCE.items()]
    with ThreadPoolExecutor(parallel) as pool:  # each thread only waits on its process
        for line in pool.map(lambda j: _mapreduce_one(j, out), jobs):
            log(f"  mapreduce {line}")
    rows = [
        json.loads(p.read_text()) for p in sorted((out / "mapreduce").glob("*.json"))
    ]
    if rows:
        write_runs(rows, out / "mapreduce_runs.csv")
    failed = [
        f"{m}_{n}" for m, n, _ in jobs if not (out / "mapreduce" / f"{m}_{n}.json").exists()
    ]
    log(f"  {len(rows)} runs -> {out / 'mapreduce_runs.csv'}" + (
        f"; FAILED (rerun the stage to retry): {' '.join(failed)}" if failed else ""
    ))
    return {"runs": len(rows), "failed": failed}


# What a stage has left to do (for scripts/supervise.sh)


def missing(stage: str, ms: list[str], mr_months: list[str], out: Path) -> list[str]:
    """What `stage` has not saved yet. Calibration and grid count only months whose
    previous stage is saved, so a month with no trips on HDFS cannot hold them up."""
    from sim import manhattan

    if stage == "demand":
        return [m for m in ms if not manhattan.demand_path(m).exists()]
    if stage == "calibrate":
        return [
            m
            for m in ms
            if manhattan.demand_path(m).exists()
            and not manhattan.calibration_path(m).exists()
        ]
    if stage == "grid":
        return [
            m
            for m in ms
            if manhattan.calibration_path(m).exists()
            and not (out / "grid" / f"{m}.jsonl").exists()
        ]
    return [
        f"{m}_{n}"
        for m in mr_months
        for n in rehearsal.MAPREDUCE
        if not (out / "mapreduce" / f"{m}_{n}.json").exists()
    ]


# The run


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "stage",
        choices=[
            "all", "demand", "calibrate", "grid", "mapreduce", "status", "missing",
            "mapreduce-one",
        ],
    )
    parser.add_argument(
        "--of",
        choices=["demand", "calibrate", "grid", "mapreduce"],
        help="missing: the stage to check (exit 1 and list what is not saved)",
    )
    parser.add_argument("--start", default="2024-01")
    parser.add_argument("--end", default="2025-12")
    parser.add_argument("--hours", nargs="+", type=int, default=list(rehearsal.HOURS))
    parser.add_argument(
        "--sensitivities", nargs="+", type=float, default=list(rehearsal.SENSITIVITIES)
    )
    parser.add_argument("--seeds", type=int, default=len(rehearsal.SEEDS))
    parser.add_argument(
        "--parallel", type=int, default=6, help="demand: months at once"
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="calibrate: processes on the master"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=38,
        help="grid: map tasks at once (80%% of 50 vCores, less the AM)",
    )
    parser.add_argument(
        "--mapreduce-months",
        nargs="+",
        default=["2024-06", "2024-12", "2025-02", "2025-06"],
    )
    parser.add_argument(
        "--grid-parallel", type=int, default=2, help="grid: month jobs at once"
    )
    parser.add_argument(
        "--mapreduce-parallel", type=int, default=6, help="mapreduce: runs at once"
    )
    # mapreduce-one: one (month, method) run, what the mapreduce stage starts per run
    parser.add_argument("--month")
    parser.add_argument("--method")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--run-id", default=None, help="resume into this run's folder")
    parser.add_argument(
        "--deployments",
        type=int,
        default=None,
        help="grid: override, for a small trial",
    )
    parser.add_argument(
        "--grid-chunk",
        type=int,
        default=0,
        help="grid: split each month into jobs of at most this many units (0: one job); "
        "keep it at most --limit / --grid-parallel so a job runs in one wave",
    )
    parser.add_argument(
        "--unit-parts",
        type=int,
        default=1,
        help="grid: score each OGD and cutting-plane curve in this many units",
    )
    args = parser.parse_args()

    ms = months(args.start, args.end)
    from sim import manhattan

    if args.stage == "mapreduce-one":
        row = rehearsal._mapreduce_run((args.month, args.method, args.budget, "hadoop"))
        tmp = args.result.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, indent=2) + "\n")
        tmp.rename(args.result)
        return

    if args.stage == "missing":
        if not args.run_id:
            sys.exit("missing: --run-id is required")
        gone = missing(args.of, ms, args.mapreduce_months, OUT / args.run_id)
        print(f"{args.of}: {len(gone)} missing" + (f": {' '.join(gone)}" if gone else ""))
        sys.exit(1 if gone else 0)

    if args.stage == "status":
        have_t = [m for m in ms if manhattan.demand_path(m).exists()]
        have_c = [m for m in ms if manhattan.calibration_path(m).exists()]
        print(
            f"demand tables {len(have_t)}/{len(ms)}, calibrations {len(have_c)}/{len(ms)}"
        )
        for d in sorted(OUT.glob("*")):
            print(d.name, sorted(p.name for p in d.iterdir()))
        return

    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = OUT / run_id
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {
            "run_id": run_id,
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "commit": (ROOT / "COMMIT").read_text().strip()
            if (ROOT / "COMMIT").exists()
            else None,
            "machine": {
                "platform": platform.platform(),
                "cpus": os.cpu_count(),
                "python": platform.python_version(),
            },
            "stage_seconds": {},
        }
    )
    manifest["settings"] = {
        "months": ms,
        "hours": args.hours,
        "sensitivities": args.sensitivities,
        "seeds": list(range(args.seeds)),
        "derandomize": list(rehearsal.DERANDOMIZE),
        "trips_per_deployment": ex.TRIPS,
        "grid_limit": args.limit,
        "grid_parallel": args.grid_parallel,
        "mapreduce_parallel": args.mapreduce_parallel,
        "grid_deployments_override": args.deployments,
        "grid_chunk": args.grid_chunk,
        "grid_unit_parts": args.unit_parts,
        "mapreduce_months": args.mapreduce_months,
        "mapreduce": {
            "hour": rehearsal.MAPREDUCE_HOUR,
            "sensitivity": rehearsal.MAPREDUCE_SENSITIVITY,
            "deployments": rehearsal.MAPREDUCE,
        },
    }

    def save() -> None:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    stages = (
        ["demand", "calibrate", "grid", "mapreduce"]
        if args.stage == "all"
        else [args.stage]
    )
    for stage in stages:
        log(f"[{stage}]")
        start = time.perf_counter()
        if stage == "demand":
            demand(ms, args.parallel)
            manifest["inputs_sha256"] = {
                str(manhattan.demand_path(m).relative_to(ROOT)): sha256(
                    manhattan.demand_path(m)
                )
                for m in ms
            }
        elif stage == "calibrate":
            calibrate(ms, sorted({*args.hours, rehearsal.MAPREDUCE_HOUR}), args.workers)
        elif stage == "grid":
            manifest["grid"] = grid(
                ms,
                args.hours,
                args.sensitivities,
                args.seeds,
                args.limit,
                out,
                args.deployments,
                args.grid_parallel,
                args.grid_chunk,
                args.unit_parts,
            )
        elif stage == "mapreduce":
            manifest["mapreduce"] = mapreduce(
                args.mapreduce_months, out, args.mapreduce_parallel
            )
        manifest["stage_seconds"][stage] = round(time.perf_counter() - start, 1)
        save()
    manifest["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    save()
    log(f"done: {out}")


if __name__ == "__main__":
    main()
