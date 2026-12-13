"""Run `jobs.trip_speeds` over the prepared trips and keep its small output.

    python3 -m ingest.speeds                       # inline, over $TRAFFIC_RAW/trips
    python3 -m ingest.speeds -r hadoop hdfs:///user/$USER/trips
    python3 -m ingest.speeds --label fhv --out hourly_speeds_fhv.csv trips/fhvhv_*.tsv

Writes `results/hourly_speeds.csv` (one row per group, weekday or weekend, and
hour) and `results/trip_cleaning.json` (how many trips the mapper kept or
dropped, and how long the job took). A run on another runner, or with
`--label`, writes `trip_cleaning_<label>.json` instead, so the timings of the
inline, single-node and cluster runs sit side by side. `--out` names another
speeds table, for a run over other trips than the ones the simulator is
calibrated on.
"""

import argparse
import csv
import json

import jobs
from ingest import RESULTS, ROOT, raw_dir
from jobs.trip_speeds import TripSpeeds


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-r", "--runner", default=None, help="inline (default) or hadoop"
    )
    parser.add_argument("--label", default=None, help="names this run's timing file")
    parser.add_argument(
        "--out", default="hourly_speeds.csv", help="the speeds table, in results/"
    )
    parser.add_argument("inputs", nargs="*", help="trip files or directories")
    args = parser.parse_args()
    inputs = args.inputs or sorted(str(p) for p in (raw_dir() / "trips").glob("*.tsv"))
    if not inputs:
        parser.error("no trips: run `python3 -m ingest.fetch` and `ingest.prepare`")

    speeds = RESULTS / args.out
    out = jobs.run(TripSpeeds, inputs, args.runner)
    label = args.label or ("" if out.runner == "inline" else out.runner)
    cleaning = RESULTS / f"trip_cleaning{'_' + label if label else ''}.json"
    RESULTS.mkdir(exist_ok=True)
    with speeds.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["group", "days", "hour", "trips", "minutes_per_mile", "mph", "log_pace_sd"]
        )
        for (group, days, hour), v in sorted(out.rows.items()):
            writer.writerow(
                [
                    group,
                    days,
                    hour,
                    v["trips"],
                    f"{v['minutes_per_mile']:.4f}",
                    f"{v['mph']:.4f}",
                    f"{v['log_pace_sd']:.4f}",
                ]
            )
    read = sum(out.counters.values())
    cleaning.write_text(
        json.dumps(
            {
                "inputs": [p.rsplit("/", 1)[-1] for p in inputs],
                "runner": out.runner,
                "seconds": round(out.seconds, 1),
                "trips_read": read,
                "counters": dict(sorted(out.counters.items())),
            },
            indent=2,
        )
        + "\n"
    )
    kept = out.counters.get("kept", 0)
    print(
        f"{read:,} trips read, {kept:,} kept ({kept / max(read, 1):.1%}), "
        f"{out.seconds:.0f} s on the {out.runner} runner"
    )
    print(f"-> {speeds.relative_to(ROOT)}, {cleaning.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
