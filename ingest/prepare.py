"""TLC parquet files -> one text line per trip, the input of `jobs.trip_speeds`.

    python3 -m ingest.prepare                  # every month that was fetched
    hadoop fs -put "$TRAFFIC_RAW/trips" trips  # then, to run the job on a cluster

Hadoop streaming reads text, so each parquet file becomes a TSV with only the
columns the job needs, the same for taxis and for Uber/Lyft:

    pickup time (ISO)<TAB>seconds<TAB>miles<TAB>pickup zone<TAB>dropoff zone<TAB>kind

Nothing is filtered here: cleaning (bad durations, trips outside Midtown) is the
mapper's work, so it is counted and runs at scale. This step needs pyarrow and
runs on the driver.
"""

from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv
import pyarrow.parquet as pq

from ingest import raw_dir

# (pickup, dropoff, miles) columns per kind of file.
COLUMNS = {
    "yellow": ("tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance"),
    "fhvhv": ("pickup_datetime", "dropoff_datetime", "trip_miles"),
}
_TSV = pyarrow.csv.WriteOptions(
    include_header=False, delimiter="\t", quoting_style="none"
)


def convert(source: Path, out: Path) -> int:
    """Write `source`'s trips to `out`; returns how many."""
    kind = source.name.split("_")[0]
    pickup, dropoff, miles = COLUMNS[kind]
    parquet = pq.ParquetFile(source)
    partial = out.with_name(out.name + ".part")
    with partial.open("wb") as sink:
        for batch in parquet.iter_batches(
            columns=[pickup, dropoff, miles, "PULocationID", "DOLocationID"]
        ):
            trips = pa.table(
                {
                    # Whole seconds: strftime would print the fraction too.
                    "pickup": pc.strftime(
                        batch[pickup].cast(pa.timestamp("s")),
                        format="%Y-%m-%dT%H:%M:%S",
                    ),
                    "seconds": pc.seconds_between(batch[pickup], batch[dropoff]),
                    "miles": batch[miles],
                    "from": batch["PULocationID"],
                    "to": batch["DOLocationID"],
                    "kind": pa.repeat(kind, len(batch)),
                }
            )
            # A null field would write as an empty one; the mapper counts those rows out.
            pyarrow.csv.write_csv(trips, sink, _TSV)
    partial.rename(out)
    return parquet.metadata.num_rows


def main() -> None:
    raw = raw_dir()
    out_dir = raw / "trips"
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for source in sorted((raw / "tlc").glob("*_tripdata_*.parquet")):
        kind, _, month = source.stem.split("_")
        out = out_dir / f"{kind}_{month}.tsv"
        if out.exists():
            print(f"have {out.name}")
            continue
        n = convert(source, out)
        total += n
        print(f"{out.name}: {n:,} trips, {out.stat().st_size / 1e6:.0f} MB")
    print(f"{total:,} trips written to {out_dir}")


if __name__ == "__main__":
    main()
