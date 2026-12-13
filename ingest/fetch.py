"""Download the raw data: TLC trip records, TLC taxi zones, NYSDOT count statistics.

    python3 -m ingest.fetch                          # the default months of yellow taxi
    python3 -m ingest.fetch --months 2026-09         # one month
    python3 -m ingest.fetch --fhv --months 2026-09   # also Uber/Lyft (about 500 MB a month)

Sources, all public and free of accounts:

- NYC TLC trip records (yellow taxi; high-volume for-hire, i.e. Uber and Lyft):
  https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- NYSDOT Traffic Data Viewer, "All Station Annualized Statistics": AADT, K and D
  factors for every count station in the state.
  https://nysdottrafficdata.drakewell.com/publicmultinodemap.asp
  The viewer's hourly per-station reports sit behind a reCAPTCHA, so they are
  not fetched here; the annual statistics are its own bulk download.

Files that already exist are skipped.
"""

import argparse
import shutil
import urllib.request
from pathlib import Path

from ingest import raw_dir

TLC = "https://d37ci6vzurychx.cloudfront.net"
NYSDOT = "https://nysdottrafficdata.drakewell.com/servfile.asp?obj=NYSDOT"

# The latest three months TLC had published when the study was run.
MONTHS = ["2026-07", "2026-08", "2026-09"]


def download(url: str, path: Path) -> None:
    if path.exists():
        print(f"have {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, partial.open("wb") as f:
        shutil.copyfileobj(response, f, 1 << 20)
    partial.rename(path)
    print(f"got  {path.name} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--months", nargs="+", default=MONTHS, metavar="YYYY-MM")
    parser.add_argument(
        "--fhv", action="store_true", help="also the high-volume for-hire files"
    )
    args = parser.parse_args()

    raw = raw_dir()
    kinds = ["yellow", "fhvhv"] if args.fhv else ["yellow"]
    for month in args.months:
        for kind in kinds:
            name = f"{kind}_tripdata_{month}.parquet"
            download(f"{TLC}/trip-data/{name}", raw / "tlc" / name)
    download(f"{TLC}/misc/taxi_zones.zip", raw / "zones" / "taxi_zones.zip")
    download(
        f"{NYSDOT}/annualized_statistics.csv",
        raw / "nysdot" / "annualized_statistics.csv",
    )
    print(f"raw data is in {raw}")


if __name__ == "__main__":
    main()
