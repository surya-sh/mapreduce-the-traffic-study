"""Manhattan's drivable roads from OpenStreetMap, as a directed graph of links.

    python3 -m ingest.network --fetch     # download from the Overpass API, then build
    python3 -m ingest.network             # build from the download

Writes `results/manhattan_links.geojson`: one feature per directed link (a
stretch of road between two intersections, one way), with its OSM name, road
class, length, lanes, free-flow speed and capacity, and its line for the map.
Only the largest strongly connected part is kept, so every link can reach and
be reached from every other.

Free-flow speeds and per-lane capacities by road class are standard planning
values (posted limits: 25 mph on city streets, 40-50 on the highways), not
measurements; `sim.manhattan` rescales them to the measured taxi speeds.
OpenStreetMap data is (c) OpenStreetMap contributors, ODbL.
"""

import argparse
import json
import math
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import networkx as nx

from ingest import RESULTS, ROOT, raw_dir

OUT = RESULTS / "manhattan_links.geojson"
OVERPASS = "https://overpass-api.de/api/interpreter"
CLASSES = (
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "unclassified",
)
QUERY = (
    '[out:json][timeout:180];area["name"="Manhattan"]["boundary"="administrative"]'
    '["admin_level"="7"]->.m;(way["highway"~"^('
    + "|".join(c + "|" + c + "_link" for c in CLASSES)
    + ')$"](area.m););out body;>;out skel qt;'
)

# Road class -> (free-flow mph, vehicles per hour per lane, default lanes one way).
ROAD = {
    "motorway": (45, 1800, 3),
    "trunk": (40, 1600, 2),
    "primary": (25, 800, 2),
    "secondary": (25, 700, 2),
    "tertiary": (25, 600, 1),
    "residential": (20, 500, 1),
    "unclassified": (20, 500, 1),
}
_M_PER_DEG_LAT = 111_200


def fetch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = urllib.parse.urlencode({"data": QUERY}).encode()
    request = urllib.request.Request(
        OVERPASS, body, headers={"User-Agent": "mapreduce-the-traffic course project"}
    )
    with urllib.request.urlopen(request, timeout=400) as response:
        path.write_bytes(response.read())


def _meters(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat = math.radians((a[1] + b[1]) / 2)
    dx = (b[0] - a[0]) * _M_PER_DEG_LAT * math.cos(lat)
    dy = (b[1] - a[1]) * _M_PER_DEG_LAT
    return math.hypot(dx, dy)


def _lanes(tags: dict[str, str], cls: str, oneway: bool) -> int:
    """Lanes in one direction."""
    for key in ("lanes:forward", "lanes"):
        try:
            n = int(float(tags[key].split(";")[0]))
        except (KeyError, ValueError):
            continue
        if key == "lanes" and not oneway:
            n = max(1, n // 2)
        return max(1, min(n, 6))
    return ROAD[cls][2]


def build(osm: dict) -> list[dict]:
    """Directed links between intersections, from an Overpass response."""
    nodes = {
        e["id"]: (e["lon"], e["lat"]) for e in osm["elements"] if e["type"] == "node"
    }
    ways = [e for e in osm["elements"] if e["type"] == "way"]

    # A node is a junction where ways meet or end: links run junction to junction.
    uses: dict[int, int] = defaultdict(int)
    for way in ways:
        for k, n in enumerate(way["nodes"]):
            uses[n] += 2 if k in (0, len(way["nodes"]) - 1) else 1
    junction = {n for n, u in uses.items() if u != 1}

    graph = nx.MultiDiGraph()
    for way in ways:
        tags = way.get("tags", {})
        cls = tags["highway"].removesuffix("_link")
        oneway = tags.get("oneway") in ("yes", "true", "1") or cls == "motorway"
        reverse = tags.get("oneway") == "-1"
        lanes = _lanes(tags, cls, oneway or reverse)
        mph, per_lane, _ = ROAD[cls]
        name = tags.get("name") or tags.get("ref") or ""
        points = [n for n in way["nodes"] if n in nodes]
        start = 0
        for k in range(1, len(points)):
            if points[k] not in junction and k != len(points) - 1:
                continue
            piece = points[start : k + 1]
            start = k
            coords = [nodes[n] for n in piece]
            length = sum(
                _meters(a, b) for a, b in zip(coords, coords[1:], strict=False)
            )
            if length < 1:
                continue
            attrs = {
                "name": name,
                "highway": cls,
                "link": tags["highway"].endswith("_link"),
                "length_m": round(length, 1),
                "lanes": lanes,
                "free_mph": mph,
                "capacity": per_lane * lanes,
            }
            directions = []
            if not reverse:
                directions.append(coords)
            if reverse or not oneway:
                directions.append(coords[::-1])
            for line in directions:
                u, v = piece[0], piece[-1]
                if line[0] != coords[0]:
                    u, v = v, u
                graph.add_edge(u, v, coords=line, **attrs)

    keep = max(nx.strongly_connected_components(graph), key=len)
    graph = graph.subgraph(keep)
    links = []
    for u, v, attrs in graph.edges(data=True):
        links.append({"from": u, "to": v, **attrs})
    links.sort(key=lambda link: (link["from"], link["to"], link["coords"][1]))
    return links


def write(links: list[dict], path: Path) -> None:
    features = []
    for i, link in enumerate(links):
        props = {k: v for k, v in link.items() if k != "coords"}
        props["id"] = i
        line = [[round(x, 6), round(y, 6)] for x, y in link["coords"]]
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "LineString", "coordinates": line},
            }
        )
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": features}, separators=(",", ":")
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--fetch", action="store_true", help="download from Overpass first"
    )
    args = parser.parse_args()
    raw = raw_dir() / "osm" / "manhattan_drive.json"
    if args.fetch or not raw.exists():
        fetch(raw)
    links = build(json.loads(raw.read_text()))
    write(links, OUT)
    km = sum(link["length_m"] for link in links) / 1000
    print(
        f"{len(links)} directed links, {km:.0f} km of road counted once per direction -> {OUT.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
