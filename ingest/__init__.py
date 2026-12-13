"""Getting the raw data and turning it into what the MapReduce jobs read.

    python3 -m ingest.fetch            # download TLC trips, taxi zones, NYSDOT counts
    python3 -m ingest.prepare          # TLC parquet -> one text line per trip
    python3 -m ingest.zones            # taxi zones -> jobs/midtown_zones.tsv
    python3 -m ingest.volumes          # NYSDOT stations -> results/route_volumes.csv

Raw files are large and never committed. They go under `data/raw`, or wherever
the `TRAFFIC_RAW` environment variable points (useful when the checkout sits in
a synced folder). The small tables made from them go in `results/`, which is
committed, so the simulator and the notebook run without the raw data.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def raw_dir() -> Path:
    """Where downloads and the trip files made from them live."""
    return Path(os.environ.get("TRAFFIC_RAW") or ROOT / "data" / "raw").expanduser()
