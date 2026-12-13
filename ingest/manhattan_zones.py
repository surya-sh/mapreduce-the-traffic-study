"""Manhattan's TLC taxi zones: the list the demand job ships, and each zone's road nodes.

    python3 -m ingest.manhattan_zones

Writes:

- `jobs/manhattan_zones.tsv`: `zone id<TAB>name`, the zones `jobs.od_demand`
  keeps (Manhattan's, without the harbor islands, which no road reaches).
- `results/manhattan_zone_nodes.json`: for each zone, the junctions of
  `results/manhattan_links.geojson` inside it, where its trips start and end
  in the simulator. A zone with no junction inside takes its nearest one.
"""

import json
import math
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point

from ingest import RESULTS, ROOT, raw_dir
from ingest.network import OUT as LINKS

ZONES = ROOT / "jobs" / "manhattan_zones.tsv"
NODES = RESULTS / "manhattan_zone_nodes.json"
HARBOR = {103, 104, 105}  # Governor's, Ellis and Liberty Islands


def manhattan_zones(archive: Path) -> gpd.GeoDataFrame:
    zones = gpd.read_file(f"zip://{archive}!taxi_zones/taxi_zones.shp").to_crs(4326)
    zones = zones[(zones["borough"] == "Manhattan") & ~zones["LocationID"].isin(HARBOR)]
    return zones.sort_values("LocationID").reset_index(drop=True)


def junctions(links_path: Path) -> dict[int, tuple[float, float]]:
    """Each link endpoint's position."""
    out: dict[int, tuple[float, float]] = {}
    for feature in json.loads(links_path.read_text())["features"]:
        props, line = feature["properties"], feature["geometry"]["coordinates"]
        out[props["from"]] = tuple(line[0])
        out[props["to"]] = tuple(line[-1])
    return out


def main() -> None:
    zones = manhattan_zones(raw_dir() / "zones" / "taxi_zones.zip")
    with ZONES.open("w") as f:
        for zone, name in zip(zones["LocationID"], zones["zone"], strict=True):
            f.write(f"{int(zone)}\t{name}\n")

    points = junctions(LINKS)
    members: dict[str, list[int]] = {}
    for zone, shape in zip(zones["LocationID"], zones.geometry, strict=True):
        inside = [n for n, (x, y) in points.items() if shape.contains(Point(x, y))]
        if not inside:
            c = shape.centroid
            inside = [min(points, key=lambda n: math.dist(points[n], (c.x, c.y)))]
        members[str(int(zone))] = sorted(inside)
    NODES.write_text(json.dumps(members, separators=(",", ":")))
    sizes = sorted(len(v) for v in members.values())
    print(
        f"{len(zones)} zones -> {ZONES.relative_to(ROOT)}; junctions per zone "
        f"{sizes[0]} to {sizes[-1]} (median {sizes[len(sizes) // 2]}) -> {NODES.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
