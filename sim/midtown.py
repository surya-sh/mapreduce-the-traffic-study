"""Midtown's routes for the toy simulator, named as OpenStreetMap names them.

Uptown trips pick an avenue (or Broadway); crosstown trips pick a numbered
street between 14th and 59th. The map draws each route by recoloring the basemap
provider's own road lines with these names, so they need to match OSM exactly.
Lengths, speeds and capacities are rough guesses, not measurements.
"""

import math
from dataclasses import dataclass

import numpy as np

from sim.network import Network

UPTOWN, CROSSTOWN = 0, 1
GROUPS = ("uptown", "crosstown")
FIRST_STREET, LAST_STREET = 14, 59
_M_PER_BLOCK = 80.0

# Manhattan's street grid: 5th Avenue at 14th Street, and how far the avenues
# lean east of true north.
_ORIGIN = (40.7358, -73.9937)
_BEARING = math.radians(29.0)
# 14th to 59th Street along an avenue, in km.
ALONG_KM = (LAST_STREET - FIRST_STREET) * _M_PER_BLOCK / 1000


def grid(lat: float, lon: float) -> tuple[float, float]:
    """A point in grid coordinates, km: (uptown from 14th St, east from 5th Ave)."""
    north = (lat - _ORIGIN[0]) * 111.2
    east = (lon - _ORIGIN[1]) * 111.32 * math.cos(math.radians(_ORIGIN[0]))
    return (
        north * math.cos(_BEARING) + east * math.sin(_BEARING),
        east * math.cos(_BEARING) - north * math.sin(_BEARING),
    )


def in_midtown(lat: float, lon: float, margin: float = 0.0) -> bool:
    """Whether a point lies between 14th and 59th Street (give or take `margin` km)."""
    along, _ = grid(lat, lon)
    return -margin <= along <= ALONG_KM + margin


@dataclass(frozen=True)
class Route:
    label: str
    osm_names: tuple[str, ...]
    group: int
    length: float  # meters
    speed: float  # free-flow, meters per second
    capacity: float  # vehicles per hour


def _ordinal(n: int) -> str:
    suffix = (
        "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    )
    return f"{n}{suffix}"


# (label, OSM names, first street it runs on in Midtown, capacity)
_AVENUES = [
    ("12th Ave", ("12th Avenue",), 22, 3200),
    ("11th Ave", ("11th Avenue",), 22, 2200),
    ("10th Ave", ("10th Avenue",), 14, 2000),
    ("9th Ave", ("9th Avenue",), 14, 2000),
    ("8th Ave", ("8th Avenue",), 14, 2000),
    ("7th Ave", ("7th Avenue",), 14, 2000),
    ("6th Ave", ("6th Avenue",), 14, 2200),
    ("5th Ave", ("5th Avenue",), 14, 2000),
    ("Madison Ave", ("Madison Avenue",), 23, 1300),
    ("Park Ave", ("Park Avenue", "Park Avenue South"), 17, 2400),
    ("Lexington Ave", ("Lexington Avenue",), 21, 1500),
    ("3rd Ave", ("3rd Avenue",), 14, 2000),
    ("2nd Ave", ("2nd Avenue",), 14, 2000),
    ("1st Ave", ("1st Avenue",), 14, 2200),
    ("Broadway", ("Broadway",), 14, 1100),
]

# Two-way crosstown streets carry more than the one-way side streets.
MAJOR_STREETS = {14, 23, 34, 42, 57}


def routes() -> list[Route]:
    out = [
        Route(
            label,
            names,
            UPTOWN,
            (LAST_STREET - first) * _M_PER_BLOCK,
            18.0 if label == "12th Ave" else 9.0,
            capacity,
        )
        for label, names, first, capacity in _AVENUES
    ]
    for street in range(FIRST_STREET, LAST_STREET + 1):
        n = _ordinal(street)
        out.append(
            Route(
                f"{n} St",
                (f"West {n} Street", f"East {n} Street"),
                CROSSTOWN,
                3000.0,
                6.0,
                1400 if street in MAJOR_STREETS else 700,
            )
        )
    return out


def network(
    routes: list[Route], load: float = 0.95, sensitivity: float = 8.0
) -> Network:
    """The routes as a `Network`, with each group's demand at `load` of its capacity."""
    capacity = np.array([r.capacity for r in routes], dtype=float)
    group = np.array([r.group for r in routes])
    demand = load * np.array([capacity[group == g].sum() for g in (UPTOWN, CROSSTOWN)])
    free_flow = np.array([r.length / r.speed / 60 for r in routes])
    return Network(free_flow, capacity, group, demand, sensitivity)
