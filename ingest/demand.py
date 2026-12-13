"""Run `jobs.od_demand` over the prepared trips and keep its output.

    python3 -m ingest.demand                       # inline, over $TRAFFIC_RAW/trips
    python3 -m ingest.demand -r hadoop hdfs:///user/$USER/traffic/trips

Writes `results/od_demand.csv.gz` (one row per origin zone, destination zone,
weekday or weekend, and hour: trips, days seen, mean minutes and miles) and
`results/od_demand_run<_label>.json` (counters and timing).
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import jobs
from ingest import RESULTS, ROOT, raw_dir
from jobs.od_demand import ODDemand

OUT = RESULTS / "od_demand.csv.gz"


def write_table(rows: dict, path: Path) -> None:
    """`jobs.od_demand` output as the demand table `sim.manhattan` reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "origin",
                "destination",
                "days",
                "hour",
                "trips",
                "dates",
                "minutes",
                "miles",
            ]
        )
        for (o, d, days, hour), (trips, dates, seconds, miles) in sorted(rows.items()):
            writer.writerow(
                [
                    o,
                    d,
                    days,
                    hour,
                    trips,
                    dates,
                    f"{seconds / trips / 60:.2f}",
                    f"{miles / trips:.3f}",
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-r", "--runner", default=None, help="inline (default) or hadoop"
    )
    parser.add_argument("--label", default=None, help="names this run's timing file")
    parser.add_argument("inputs", nargs="*", help="trip files or directories")
    args = parser.parse_args()
    inputs = args.inputs or sorted(str(p) for p in (raw_dir() / "trips").glob("*.tsv"))
    if not inputs:
        parser.error("no trips: run `python3 -m ingest.fetch` and `ingest.prepare`")

    out = jobs.run(ODDemand, inputs, args.runner)
    write_table(out.rows, OUT)
    label = args.label or ("" if out.runner == "inline" else out.runner)
    run = RESULTS / f"od_demand_run{'_' + label if label else ''}.json"
    read = sum(out.counters.values())
    run.write_text(
        json.dumps(
            {
                "inputs": [p.rsplit("/", 1)[-1] for p in inputs],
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
        f"{read:,} trips read, {kept:,} kept ({kept / max(read, 1):.1%}), {len(out.rows):,} rows, "
        f"{out.seconds:.0f} s on the {out.runner} runner -> {OUT.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
