"""NYSDOT count stations -> daily and peak-hour volume for each Midtown route.

    python3 -m ingest.volumes      # writes results/route_volumes.csv

The source is the NYSDOT Traffic Data Viewer's "All Station Annualized
Statistics" (`ingest.fetch`): for every count station, its annual average daily
traffic (AADT), K factor (the share of a day's traffic in the peak hour) and D
factor (the share in the busier direction). Stations are matched to the
simulator's routes by street name. A route takes the median of its stations
between 14th and 59th Street; if it has none there, of its nearest Manhattan
station; if it has none at all, of the routes like it.
"""

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

from ingest import RESULTS, ROOT, raw_dir
from sim.midtown import ALONG_KM, CROSSTOWN, MAJOR_STREETS, Route, grid, routes

OUT = RESULTS / "route_volumes.csv"

# How NYSDOT's "Route" column names each avenue.
_AVENUES = {
    "12th Ave": ("12TH AVE",),
    "11th Ave": ("11TH AVE",),
    "10th Ave": ("10TH AVE",),
    "9th Ave": ("9TH AVE",),
    "8th Ave": ("8TH AVE",),
    "7th Ave": ("7TH AVE",),
    "6th Ave": ("AV OF THE AMRCS", "6TH AVE"),
    "5th Ave": ("5TH AVE",),
    "Madison Ave": ("MADISON AVE",),
    "Park Ave": ("PARK AVE", "PARK AVE SOUTH", "PARK AVE VIADUCT"),
    "Lexington Ave": ("LEXINGTON AVE",),
    "3rd Ave": ("3RD AVE",),
    "2nd Ave": ("2ND AVE",),
    "1st Ave": ("1ST AVE",),
    "Broadway": ("BROADWAY",),
}
_STREET = re.compile(r"^[EW] (\d+)(?:ST|ND|RD|TH)? ST$")


def _label(route: str) -> str | None:
    """The simulator's label for an NYSDOT route name, if it has one."""
    street = _STREET.match(route)
    if street:
        n = int(street.group(1))
        suffix = (
            "th"
            if 11 <= n % 100 <= 13
            else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        )
        return f"{n}{suffix} St"
    for label, names in _AVENUES.items():
        if route in names:
            return label
    return None


def stations(path: Path) -> dict[str, list[dict[str, float]]]:
    """Manhattan stations with a count, by the route label they belong to."""
    found: dict[str, list[dict[str, float]]] = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["County"].lower() != "new york" or not row["AADT"]:
                continue
            label = _label(row["Route"].strip().upper())
            if label is None:
                continue
            along, _ = grid(float(row["Latitude"]), float(row["Longitude"]))
            found[label].append(
                {
                    "aadt": float(row["AADT"]),
                    "k": float(row["K-Factor"] or "nan"),
                    "d": float(row["D-Factor"] or "nan"),
                    # km outside the 14th-59th Street band; 0 inside it.
                    "outside": max(-along, along - ALONG_KM, 0.0),
                }
            )
    return found


def _median(values: list[float]) -> float:
    values = [v for v in values if v == v]
    return statistics.median(values) if values else float("nan")


def volumes(path: Path) -> list[dict[str, object]]:
    found = stations(path)
    rows: list[dict[str, object]] = []
    for route in routes():
        mine = found.get(route.label, [])
        inside = [s for s in mine if s["outside"] == 0.0]
        if inside:
            used, source = inside, "Midtown stations"
        elif mine:
            used, source = [min(mine, key=lambda s: s["outside"])], "nearest station"
        else:
            used, source = [], "like routes"
        rows.append(
            {
                "route": route.label,
                "stations": len(used),
                "aadt": _median([s["aadt"] for s in used]),
                "k_factor": _median([s["k"] for s in used]),
                "d_factor": _median([s["d"] for s in used]),
                "source": source,
            }
        )
    _impute(rows, routes())
    for row in rows:
        row["peak_hour_volume"] = round(float(row["aadt"]) * float(row["k_factor"]))  # type: ignore[arg-type]
    return rows


def _kind(route: Route) -> str:
    if route.group != CROSSTOWN:
        return "avenue"
    return (
        "major street"
        if int(re.sub(r"\D", "", route.label)) in MAJOR_STREETS
        else "street"
    )


def _impute(rows: list[dict[str, object]], all_routes: list[Route]) -> None:
    """Fill routes with no station from the median of routes of the same kind."""
    for field in ("aadt", "k_factor", "d_factor"):
        known: dict[str, list[float]] = defaultdict(list)
        for row, route in zip(rows, all_routes, strict=True):
            value = float(row[field])  # type: ignore[arg-type]
            if value == value:
                known[_kind(route)].append(value)
        for row, route in zip(rows, all_routes, strict=True):
            if float(row[field]) != float(row[field]):  # type: ignore[arg-type]
                row[field] = statistics.median(known[_kind(route)])


def main() -> None:
    rows = volumes(raw_dir() / "nysdot" / "annualized_statistics.csv")
    RESULTS.mkdir(exist_ok=True)
    fields = [
        "route",
        "stations",
        "aadt",
        "k_factor",
        "d_factor",
        "peak_hour_volume",
        "source",
    ]
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "aadt": round(float(row["aadt"])),  # type: ignore[arg-type]
                    "k_factor": round(float(row["k_factor"]), 3),  # type: ignore[arg-type]
                    "d_factor": round(float(row["d_factor"]), 3),  # type: ignore[arg-type]
                }
            )
    by_source: dict[str, int] = defaultdict(int)
    for row in rows:
        by_source[str(row["source"])] += 1
    print(f"{len(rows)} routes ({dict(by_source)}) -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
