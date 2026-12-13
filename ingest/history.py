"""Every month of TLC trips, 2019 on, straight into HDFS as gzipped trip lines.

    python3 -m ingest.history                               # 2019-01 to 2026-09, both kinds
    python3 -m ingest.history --start 2024-01 --end 2025-12 --kinds yellow

Meant for the cluster: for each month and kind it downloads the parquet file,
writes the same lines as `ingest.prepare` (gzipped: Hadoop streaming reads gzip
directly, and plain text would not fit on a shared HDFS), puts the result in
HDFS under `--hdfs` (default `traffic/history/<kind>/<kind>_<month>.tsv.gz`),
and deletes both local files. A month already in HDFS is skipped, so the
script can be stopped and restarted. Problems (a missing month, a column TLC
renamed) are logged and skipped, not fatal.

Yellow taxi uses zones throughout this range; high-volume for-hire (Uber,
Lyft) starts in 2019-02.
"""

import argparse
import gzip
import subprocess
import time
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv
import pyarrow.parquet as pq

from ingest import raw_dir
from ingest.prepare import COLUMNS

TLC = "https://d37ci6vzurychx.cloudfront.net/trip-data"
_TSV = pyarrow.csv.WriteOptions(
    include_header=False, delimiter="\t", quoting_style="none"
)


def months(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def in_hdfs(path: str) -> bool:
    return (
        subprocess.run(
            ["hadoop", "fs", "-test", "-e", path], capture_output=True
        ).returncode
        == 0
    )


def convert(source: Path, out: Path, kind: str) -> int:
    pickup, dropoff, miles = COLUMNS[kind]
    parquet = pq.ParquetFile(source)
    names = set(parquet.schema_arrow.names)
    missing = {pickup, dropoff, miles, "PULocationID", "DOLocationID"} - names
    if missing:
        raise ValueError(f"columns missing: {sorted(missing)}")
    with gzip.open(out, "wb", compresslevel=5) as sink:
        for batch in parquet.iter_batches(
            columns=[pickup, dropoff, miles, "PULocationID", "DOLocationID"]
        ):
            start = batch[pickup].cast(pa.timestamp("s"))
            trips = pa.table(
                {
                    "pickup": pc.strftime(start, format="%Y-%m-%dT%H:%M:%S"),
                    "seconds": pc.seconds_between(
                        start, batch[dropoff].cast(pa.timestamp("s"))
                    ),
                    "miles": batch[miles],
                    "from": batch["PULocationID"],
                    "to": batch["DOLocationID"],
                    "kind": pa.repeat(kind, len(batch)),
                }
            )
            pyarrow.csv.write_csv(trips, sink, _TSV)
    return parquet.metadata.num_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--start", default="2019-01")
    parser.add_argument("--end", default="2026-09")
    parser.add_argument("--kinds", nargs="+", default=["yellow", "fhvhv"])
    parser.add_argument("--hdfs", default="traffic/history")
    args = parser.parse_args()

    work = raw_dir() / "history"
    work.mkdir(parents=True, exist_ok=True)
    total = 0
    for month in months(args.start, args.end):
        for kind in args.kinds:
            if kind == "fhvhv" and month < "2019-02":
                continue
            target = f"{args.hdfs}/{kind}/{kind}_{month}.tsv.gz"
            if in_hdfs(target):
                print(f"have {target}", flush=True)
                continue
            began = time.time()
            parquet = work / f"{kind}_tripdata_{month}.parquet"
            text = work / f"{kind}_{month}.tsv.gz"
            try:
                request = urllib.request.Request(
                    f"{TLC}/{kind}_tripdata_{month}.parquet",
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                with (
                    urllib.request.urlopen(request, timeout=600) as r,
                    parquet.open("wb") as f,
                ):
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                n = convert(parquet, text, kind)
                subprocess.run(
                    ["hadoop", "fs", "-mkdir", "-p", f"{args.hdfs}/{kind}"],
                    check=True,
                    capture_output=True,
                )
                subprocess.run(
                    ["hadoop", "fs", "-put", "-f", str(text), target],
                    check=True,
                    capture_output=True,
                )
                total += n
                print(
                    f"{kind} {month}: {n:,} trips, {text.stat().st_size / 1e6:.0f} MB gz, "
                    f"{time.time() - began:.0f} s -> {target}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001 - one bad month must not stop the rest
                print(f"SKIPPED {kind} {month}: {type(e).__name__}: {e}", flush=True)
            finally:
                parquet.unlink(missing_ok=True)
                text.unlink(missing_ok=True)
    print(f"done: {total:,} trips added", flush=True)


if __name__ == "__main__":
    main()
