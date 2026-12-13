"""Re-score the cutting-plane curves of a finished run whose weights LP fell back.

    python3 -m experiments.rescore 2d1201 --start 2022-01 --end 2025-12 --parallel 3 --limit 36

Before commit 4a70026, a checkpoint whose mixture linear program stalled handed over
the best single deployed model, far worse than the mixture before it, and "stays
below target" then counted the crossing late. A curve is affected when, after a
mixture of several models, some checkpoint hands over one. This reruns those
curves (exact response, the run's own deployments) as YARN jobs of at most
`--chunk` units, one month per job, like the grid stage of `experiments.overnight`,
and saves each job's rows as soon as it succeeds in
`results/overnight/<run>/rescore/<month>.pNNofMM.jsonl`; a rerun skips saved jobs.
`--start`/`--end` pick months, so the work can be split between machines.
"""

import argparse
import csv
import json
import shutil
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments import overnight
from experiments.overnight import OUT, _archive, _grid_job, _save, log, parts


def affected(gap_curves: Path) -> list[tuple[str, int, float]]:
    """(month, hour, sensitivity) of each exact cutting-plane curve with a fallback."""
    curves: dict[tuple, list[tuple[int, int]]] = defaultdict(list)
    with gap_curves.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == "cutting_plane" and r["seed"] == "exact":
                key = (r["month"], int(r["hour"]), float(r["sensitivity"]))
                curves[key].append((int(r["k"]), int(r["support"])))
    out = []
    for key, rows in sorted(curves.items()):
        mixed = False
        for _, support in sorted(rows):
            if support > 1:
                mixed = True
            elif mixed:
                out.append(key)
                break
    return out


def _job(run: str, month: str, i: int, n: int, units: list[dict], limit: int) -> str:
    out = OUT / run / "rescore"
    path = out / f"{month}.p{i:02d}of{n:02d}.jsonl"
    if path.exists():
        return f"{path.name}: have its rows"
    stage = Path(tempfile.mkdtemp(prefix=f"rescore-{month}-"))
    try:
        hours = sorted({int(u["hour"]) for u in units})
        archive = _archive(stage, [month], hours)
        shutil.copytree(
            overnight.ROOT / "jobs",
            stage / "jobs",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        start = time.perf_counter()
        rows, attempt = _grid_job(
            f"rescore_{run}_{path.stem}", units, stage, archive, limit, out, 3
        )
        if rows is None:
            return f"{path.name}: FAILED after {attempt} attempts"
        _save(path, rows)
        return (
            f"{path.name}: {len(units)} units, {len(rows)} rows, "
            f"{time.perf_counter() - start:.0f} s, attempt {attempt}"
        )
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run")
    parser.add_argument("--start", default="0000-00")
    parser.add_argument("--end", default="9999-99")
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--limit", type=int, default=36, help="map tasks in all")
    parser.add_argument("--chunk", type=int, default=12, help="units per job at most")
    args = parser.parse_args()

    run_dir = OUT / args.run
    settings = json.loads((run_dir / "manifest.json").read_text())["settings"]
    deployments = settings.get("grid_deployments_override")
    curves = [
        c
        for c in affected(run_dir / "gap_curves.csv")
        if args.start <= c[0] <= args.end
    ]
    by_month: dict[str, list[dict]] = defaultdict(list)
    for month, hour, s in curves:
        unit = {
            "exp": "targets",
            "region": "manhattan",
            "month": month,
            "hour": hour,
            "s": s,
            "trips": 0,
            "method": "cutting_plane",
            "seed": "exact",
        }
        if deployments:
            unit["deployments"] = deployments
        by_month[month].append(unit)
    jobs = [
        (month, i, len(split), part)
        for month, units in sorted(by_month.items())
        for split in [parts(units, args.chunk)]
        for i, part in enumerate(split)
    ]
    (run_dir / "rescore").mkdir(exist_ok=True)
    per_job = max(1, args.limit // args.parallel)
    log(
        f"rescore {args.run}: {len(curves)} curves in {len(by_month)} months, "
        f"{len(jobs)} jobs, {args.parallel} at once, at most {per_job} tasks each"
    )
    with ThreadPoolExecutor(args.parallel) as pool:  # each thread waits on its job
        for line in pool.map(lambda j: _job(args.run, *j[:3], j[3], per_job), jobs):
            log(f"  {line}")
    log("rescore: done")


if __name__ == "__main__":
    main()
