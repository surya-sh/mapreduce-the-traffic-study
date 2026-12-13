"""One month's Manhattan demand table, and its calibration, from that month's TLC trips.

    python3 -m ingest.months 2024-12 2025-02              # taxis and Uber/Lyft, inline
    python3 -m ingest.months 2025-02 --kinds yellow -r local
    python3 -m ingest.months 2024-12 --calibrate-only     # tables already made

For each month: download the month's TLC parquet files (`--kinds`, default
yellow taxi and high-volume for-hire), turn them into the trip lines
`ingest.prepare` writes (gzipped, under `$TRAFFIC_RAW/months/`; kept, so a
rerun skips the download), run `jobs.od_demand` over them, and write

- `results/manhattan/months/od_demand_<month>.csv.gz`: the demand table, same
  columns as `results/od_demand.csv.gz`;
- `results/manhattan/months/od_demand_run_<month>.json`: counters and timing;
- `results/manhattan/months/calibration_<month>.json`: `sim.manhattan.calibrate`
  on that month alone (free-flow multiplier and demand expansion).

The road network and corridors are the study's (`results/manhattan_links.geojson`),
so every month's network has the same 181 corridors.
"""

import argparse
import json
import time
import urllib.request

import jobs
from ingest import ROOT, raw_dir
from ingest.demand import write_table
from ingest.history import TLC, convert
from jobs.od_demand import ODDemand
from sim import manhattan


def fetch(month: str, kind: str) -> str:
    """The month's trip lines for `kind`, downloaded and converted if not there yet."""
    work = raw_dir() / "months"
    work.mkdir(parents=True, exist_ok=True)
    text = work / f"{kind}_{month}.tsv.gz"
    if text.exists():
        return str(text)
    parquet = work / f"{kind}_tripdata_{month}.parquet"
    began = time.time()
    request = urllib.request.Request(
        f"{TLC}/{kind}_tripdata_{month}.parquet",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    partial = text.with_suffix(".partial")
    try:
        with urllib.request.urlopen(request, timeout=600) as r, parquet.open("wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        n = convert(parquet, partial, kind)
        partial.rename(text)  # only a complete file counts as fetched
    finally:
        parquet.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    print(
        f"  {kind} {month}: {n:,} trips, {text.stat().st_size / 1e6:.0f} MB gz, "
        f"{time.time() - began:.0f} s",
        flush=True,
    )
    return str(text)


def demand(month: str, kinds: list[str], runner: str | None) -> None:
    inputs = [fetch(month, kind) for kind in kinds]
    out = jobs.run(ODDemand, inputs, runner)
    write_table(out.rows, manhattan.demand_path(month))
    read = sum(out.counters.values())
    run = manhattan.MONTHS / f"od_demand_run_{month}.json"
    run.write_text(
        json.dumps(
            {
                "month": month,
                "kinds": kinds,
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
    kept = out.counters.get("kept", 0)
    print(
        f"  {month}: {read:,} trips read, {kept:,} kept, {len(out.rows):,} rows, "
        f"{out.seconds:.0f} s -> {manhattan.demand_path(month).relative_to(ROOT)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("months", nargs="+", help="YYYY-MM")
    parser.add_argument("--kinds", nargs="+", default=["yellow", "fhvhv"])
    parser.add_argument(
        "-r", "--runner", default=None, help="inline (default), local or hadoop"
    )
    parser.add_argument(
        "--hour", type=int, default=17, help="the hour the expansion is fitted at"
    )
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="skip the trips; tables must exist",
    )
    args = parser.parse_args()
    for month in args.months:
        print(month, flush=True)
        if not args.calibrate_only:
            demand(month, args.kinds, args.runner)
        fit = manhattan.calibrate(args.hour, "weekday", month)
        print(f"  calibration: {fit}", flush=True)


if __name__ == "__main__":
    main()
