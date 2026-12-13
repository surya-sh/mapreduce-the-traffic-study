"""TLC taxi zones in Midtown, as the small table `jobs.trip_speeds` ships to its mappers.

    python3 -m ingest.zones        # writes jobs/midtown_zones.tsv

A zone is in Midtown when its centroid lies between 14th and 59th Street. Each
row is `zone id<TAB>km uptown of 14th St<TAB>km east of 5th Ave<TAB>name`, in
the grid's own coordinates (`sim.midtown.grid`), so a mapper can tell an uptown
trip from a crosstown one with two subtractions. The table is committed: it is
19 lines and only changes if TLC redraws its zones.
"""

from pathlib import Path

import geopandas as gpd

from ingest import ROOT, raw_dir
from sim.midtown import grid, in_midtown

OUT = ROOT / "jobs" / "midtown_zones.tsv"


def midtown_zones(archive: Path) -> list[tuple[int, float, float, str]]:
    zones = gpd.read_file(f"zip://{archive}!taxi_zones/taxi_zones.shp")
    zones = zones[zones["borough"] == "Manhattan"]
    centroids = zones.geometry.centroid.to_crs(4326)
    rows = []
    for zone, name, point in zip(
        zones["LocationID"], zones["zone"], centroids, strict=True
    ):
        if in_midtown(point.y, point.x):
            along, east = grid(point.y, point.x)
            rows.append((int(zone), along, east, str(name)))
    return sorted(rows)


def main() -> None:
    rows = midtown_zones(raw_dir() / "zones" / "taxi_zones.zip")
    with OUT.open("w") as f:
        for zone, along, east, name in rows:
            f.write(f"{zone}\t{along:.3f}\t{east:.3f}\t{name}\n")
    print(f"{len(rows)} Midtown zones -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
