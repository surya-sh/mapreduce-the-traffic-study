"""All of Manhattan on its real road network: corridors, paths, and the simulator.

Built from three tables in `results/`:

- `manhattan_links.geojson` (`ingest.network`): 13,578 directed OSM road links.
- `manhattan_zone_nodes.json` (`ingest.manhattan_zones`): the junctions in each
  TLC taxi zone.
- `od_demand.csv.gz` (`jobs.od_demand`): hourly trips and mean travel times
  between every pair of zones.

**Months.** With `month="YYYY-MM"` the demand table is that month's instead
(`manhattan/months/od_demand_<month>.csv.gz`, from `ingest.months`), and so is
the calibration (`manhattan/months/calibration_<month>.json`). The road
network and its corridors stay the same, so a model (one pace per corridor)
means the same thing in every month; what changes is who drives where, how
many, and how long their trips took.

**Corridors.** The ETA model cannot predict 13,578 links: the cutting plane
needs a few deployments per parameter. So links are grouped into corridors, and
the model predicts one pace (minutes per km) per corridor. A major road (a
motorway, trunk, primary or secondary road whose name covers at least
`MAJOR_KM` of the network) is split by direction and into bands of
`BAND_KM` along the island; everything else is pooled into local streets by
band, orientation (along or across the island) and direction.

**Paths.** Trips in a zone start and end anywhere in it, so each zone has
`ACCESS` access junctions spread over it, and a zone pair's trips are split
evenly over `ACCESS` access pairs (fixed, not a choice). Each access pair gets
up to `PATHS` distinct routes: the fastest at free flow, then the fastest again
with the links already used made `PENALTY` times slower. Path sets are cached
under the raw-data folder, since finding them takes a minute.

**Response.** Drivers between a pair split over its paths by a logit on the
paths' *predicted* times (each corridor's predicted pace times the km the path
spends on it), with `sensitivity` as in `sim.network`. Link flows follow, and
each link's time follows its flow through the BPR function. A corridor's
realized pace is its links' total vehicle time over their total vehicle km.

`ManhattanNetwork` offers the same interface as `sim.network.Network`, with
corridors in the place of routes and path shares in the place of route shares,
so `sim.problem.Problem` and every method in `sim.methods` run on it unchanged.
"""

import csv
import gzip
import hashlib
import heapq
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from sim.midtown import grid

RESULTS = Path(__file__).resolve().parent.parent / "results"
LINKS = RESULTS / "manhattan_links.geojson"
ZONE_NODES = RESULTS / "manhattan_zone_nodes.json"
DEMAND = RESULTS / "od_demand.csv.gz"
MONTHS = RESULTS / "manhattan" / "months"


def demand_path(month: str | None = None) -> Path:
    """The demand table: the base one, or one month's (`ingest.months`)."""
    return DEMAND if month is None else MONTHS / f"od_demand_{month}.csv.gz"


MAJOR = ("motorway", "trunk", "primary", "secondary")
MAJOR_KM = 4.0
BAND_KM = 4.0
PATHS = 3
ACCESS = 3
PENALTY = 1.6
MIN_TRIPS_PER_DAY = 0.5  # zone pairs below this at the hour are left out


@dataclass(frozen=True)
class Links:
    """The road graph: one entry per directed link."""

    tail: np.ndarray  # node index each link leaves
    head: np.ndarray  # node index it enters
    km: np.ndarray
    free_min: np.ndarray  # minutes at free flow
    capacity: np.ndarray  # vehicles per hour
    corridor: np.ndarray  # corridor index
    corridors: list[str]  # corridor labels
    nodes: list[int]  # OSM id of each node index
    lines: list[list[list[float]]]  # each link's (lon, lat) line, for the map
    names: list[str]


def _corridor_key(
    props: dict,
    line: list[list[float]],
    total_m: dict[str, float],
    band_km: float = BAND_KM,
    major_km: float = MAJOR_KM,
) -> str:
    (ax, ay), (bx, by) = line[0], line[-1]
    ga, gb = grid(ay, ax), grid(by, bx)
    along_km = (ga[0] + gb[0]) / 2
    d_along, d_east = gb[0] - ga[0], gb[1] - ga[1]
    along = abs(d_along) >= abs(d_east)
    if along:
        heading = "uptown" if d_along >= 0 else "downtown"
    else:
        heading = "eastbound" if d_east >= 0 else "westbound"
    band = math.floor((along_km + 5) / band_km)
    lo, hi = band * band_km - 5, (band + 1) * band_km - 5
    where = f"{lo:+.0f} to {hi:+.0f} km"
    name = props["name"]
    if props["highway"] in MAJOR and name and total_m[name] >= major_km * 1000:
        return f"{name}, {heading}, {where}"
    return f"Local streets, {heading}, {where}"


def load_links(
    path: Path = LINKS, band_km: float = BAND_KM, major_km: float = MAJOR_KM
) -> Links:
    """The links, grouped into corridors (smaller `band_km`, more corridors)."""
    features = json.loads(path.read_text())["features"]
    total_m: dict[str, float] = defaultdict(float)
    for f in features:
        total_m[f["properties"]["name"]] += f["properties"]["length_m"]
    node_index: dict[int, int] = {}
    keys: dict[str, int] = {}
    tail, head, km, free, cap, corr, lines, names = [], [], [], [], [], [], [], []
    for f in features:
        p, line = f["properties"], f["geometry"]["coordinates"]
        tail.append(node_index.setdefault(p["from"], len(node_index)))
        head.append(node_index.setdefault(p["to"], len(node_index)))
        km.append(p["length_m"] / 1000)
        free.append(p["length_m"] / 1000 / (p["free_mph"] * 1.609344) * 60)
        cap.append(p["capacity"])
        key = _corridor_key(p, line, total_m, band_km, major_km)
        corr.append(keys.setdefault(key, len(keys)))
        lines.append(line)
        names.append(p["name"])
    return Links(
        np.array(tail),
        np.array(head),
        np.array(km),
        np.array(free),
        np.array(cap, dtype=float),
        np.array(corr),
        list(keys),
        list(node_index),
        lines,
        names,
    )


def _shortest(
    out_links: list[list[int]], links: Links, cost: np.ndarray, source: int, target: int
) -> list[int] | None:
    """Dijkstra from source to target; the path as link indices."""
    best = {source: 0.0}
    via: dict[int, int] = {}
    queue = [(0.0, source)]
    while queue:
        d, node = heapq.heappop(queue)
        if node == target:
            break
        if d > best[node]:
            continue
        for link in out_links[node]:
            nxt = int(links.head[link])
            nd = d + cost[link]
            if nd < best.get(nxt, math.inf):
                best[nxt] = nd
                via[nxt] = link
                heapq.heappush(queue, (nd, nxt))
    if target not in via:
        return None
    path = []
    node = target
    while node != source:
        link = via[node]
        path.append(link)
        node = int(links.tail[link])
    return path[::-1]


def _positions(links: Links) -> dict[int, list[float]]:
    pos: dict[int, list[float]] = {}
    for i, line in enumerate(links.lines):
        pos.setdefault(int(links.tail[i]), line[0])
        pos.setdefault(int(links.head[i]), line[-1])
    return pos


def _access(
    nodes: list[int], pos: dict[int, list[float]], k: int = ACCESS
) -> list[int]:
    """k junctions spread over a zone: k-means on their positions, the junction nearest each center."""
    pts = np.array([pos[n] for n in nodes])
    if len(nodes) <= k:
        return [nodes[i % len(nodes)] for i in range(k)]
    # Deterministic start: the junctions at evenly spaced ranks along the zone's longer side.
    axis = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
    order = np.argsort(pts[:, axis])
    centers = pts[
        order[np.linspace(0, len(nodes) - 1, k + 2)[1:-1].round().astype(int)]
    ]
    for _ in range(20):
        label = np.argmin(((pts[:, None, :] - centers[None]) ** 2).sum(axis=2), axis=1)
        centers = np.array(
            [
                pts[label == j].mean(axis=0) if (label == j).any() else centers[j]
                for j in range(k)
            ]
        )
    return [nodes[int(np.argmin(((pts - c) ** 2).sum(axis=1)))] for c in centers]


def read_demand(
    path: Path = DEMAND, days: str = "weekday"
) -> dict[tuple[int, int, int], tuple[float, float]]:
    """(origin, destination, hour) -> (trips per day, mean minutes)."""
    out = {}
    with gzip.open(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            if row["days"] != days:
                continue
            key = (int(row["origin"]), int(row["destination"]), int(row["hour"]))
            out[key] = (int(row["trips"]) / int(row["dates"]), float(row["minutes"]))
    return out


@dataclass
class ManhattanNetwork:
    """The simulator, in `sim.network.Network`'s interface (see the module docstring)."""

    links: Links
    paths: sp.csr_matrix  # (paths, links): 1 where a path uses a link
    path_km: sp.csr_matrix  # (paths, corridors): km each path spends on each corridor
    pair: np.ndarray  # zone pair index of each path
    demand: np.ndarray  # vehicles per hour per zone pair
    pairs: list[tuple[int, int]]  # (origin zone, destination zone) per pair
    observed_min: np.ndarray  # measured mean minutes per pair (TLC), for calibration
    sensitivity: float = 1.0
    free_mult: float = 1.0  # free-flow time multiplier (calibrated)
    _corridor_km: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        n_corr = len(self.links.corridors)
        self._link_to_corr = sp.csr_matrix(
            (
                np.ones(len(self.links.km)),
                (self.links.corridor, np.arange(len(self.links.km))),
            ),
            shape=(n_corr, len(self.links.km)),
        )
        self._corridor_km = self._link_to_corr @ self.links.km
        self._pair_of = sp.csr_matrix(
            (np.ones(len(self.pair)), (self.pair, np.arange(len(self.pair)))),
            shape=(len(self.pairs), len(self.pair)),
        )

    # The Network interface, over corridors

    @property
    def free_link_min(self) -> np.ndarray:
        return self.links.free_min * self.free_mult

    @property
    def free_flow(self) -> np.ndarray:
        """Free-flow pace per corridor, minutes per km."""
        return (self._link_to_corr @ self.free_link_min) / self._corridor_km

    @property
    def capacity(self) -> np.ndarray:
        return self._link_to_corr @ self.links.capacity

    @property
    def group(self) -> np.ndarray:
        """Every corridor in one group: the methods only use it through `respond`."""
        return np.zeros(len(self.links.corridors), dtype=int)

    def link_flows(self, shares: np.ndarray) -> np.ndarray:
        """Vehicles per hour on each link when each pair splits by path `shares`."""
        return self.paths.T @ (self.demand[self.pair] * shares)

    def link_times(self, shares: np.ndarray) -> np.ndarray:
        x = self.link_flows(shares) / self.links.capacity
        return self.free_link_min * (1 + 0.15 * x**4)

    def times(self, shares: np.ndarray) -> np.ndarray:
        """Realized pace per corridor: vehicle minutes over vehicle km (free flow if empty)."""
        flow = self.link_flows(shares)
        vmin = self._link_to_corr @ (flow * self.link_times(shares))
        vkm = self._link_to_corr @ (flow * self.links.km)
        free = self.free_flow
        empty = vkm < 1e-9
        return np.where(empty, free, vmin / np.where(empty, 1, vkm))

    def flows(self, shares: np.ndarray) -> np.ndarray:
        """Vehicle km per hour on each corridor: how many records each would log."""
        return self._link_to_corr @ (self.link_flows(shares) * self.links.km)

    def path_times(self, pace: np.ndarray) -> np.ndarray:
        return self.path_km @ pace

    def respond(self, predicted: np.ndarray) -> np.ndarray:
        """Each pair's split over its paths, by a logit on predicted path times."""
        t = self.path_times(predicted)
        best = np.full(len(self.pairs), np.inf)
        np.minimum.at(best, self.pair, t)
        mean = (self._pair_of @ t) / np.asarray(self._pair_of.sum(axis=1)).ravel()
        z = -self.sensitivity * (t - best[self.pair]) / mean[self.pair]
        e = np.exp(z)
        return e / (self._pair_of.T @ (self._pair_of @ e))

    def habit(self) -> np.ndarray:
        """Before any model: drivers split by the free-flow times, as a seasoned driver knows them."""
        return self.respond(self.free_flow)

    def congestion(self, shares: np.ndarray) -> np.ndarray:
        return 1 - self.free_flow / self.times(shares)

    # For calibration and the map

    def pair_minutes(self, shares: np.ndarray) -> np.ndarray:
        """Mean realized minutes per pair, over its paths' drivers."""
        t = self.paths @ self.link_times(shares)
        return self._pair_of @ (shares * t)

    def link_congestion(self, shares: np.ndarray) -> np.ndarray:
        return 1 - self.free_link_min / self.link_times(shares)


def _path_sets(hour: int, days: str, links: Links, month: str | None = None) -> dict:
    """Access pairs and their paths at `hour` (cached; see the module docstring)."""
    from ingest import raw_dir  # the cache lives with the raw data, not in the repo

    demand = demand_path(month)
    suffix = "" if month is None else f"_{month}"
    cache = (
        raw_dir()
        / "cache"
        / f"manhattan_paths_{days}_{hour:02d}_a{ACCESS}_p{PATHS}{suffix}.json"
    )
    # Keyed on the inputs' contents, not their times: a copy of the repo (a
    # cluster task's archive) must find the same cache.
    stamp = [_digest(demand), _digest(LINKS), _digest(ZONE_NODES)]
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved["stamp"] == stamp:
            return saved

    zone_nodes = json.loads(ZONE_NODES.read_text())
    index = {osm: i for i, osm in enumerate(links.nodes)}
    pos = _positions(links)
    access = {
        int(z): _access([index[n] for n in nodes if n in index], pos)
        for z, nodes in zone_nodes.items()
        if any(n in index for n in nodes)
    }
    out_links: list[list[int]] = [[] for _ in links.nodes]
    for i, t in enumerate(links.tail):
        out_links[int(t)].append(i)

    groups = []  # one per access pair: (origin, destination, share, minutes, per day, paths)
    for (o, d, h), (per_day, minutes) in sorted(read_demand(demand, days).items()):
        if (
            h != hour
            or per_day < MIN_TRIPS_PER_DAY
            or o not in access
            or d not in access
        ):
            continue
        for k in range(ACCESS):
            a, b = access[o][k], access[d][k]
            if a == b:
                continue
            cost = links.free_min.copy()
            found: list[list[int]] = []
            for _ in range(PATHS * 2):
                path = _shortest(out_links, links, cost, a, b)
                if path is None:
                    break
                if path not in found:
                    found.append(path)
                if len(found) == PATHS:
                    break
                cost[path] *= PENALTY
            if found:
                groups.append([o, d, per_day / ACCESS, minutes, found])
    saved = {"stamp": stamp, "groups": groups}
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Written whole, then renamed: parallel tasks may build the same cache.
    partial = cache.with_suffix(f".{os.getpid()}.partial")
    partial.write_text(json.dumps(saved, separators=(",", ":")))
    partial.replace(cache)
    return saved


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build(
    hour: int = 17,
    days: str = "weekday",
    sensitivity: float = 1.0,
    expansion: float = 1.0,
    free_mult: float = 1.0,
    band_km: float = BAND_KM,
    major_km: float = MAJOR_KM,
    month: str | None = None,
) -> ManhattanNetwork:
    """The network at `hour`, demand = TLC trips per day at that hour x `expansion`.

    Its "pairs" are access pairs: a zone pair appears `ACCESS` times, each with
    a third of the pair's demand.
    """
    links = load_links(band_km=band_km, major_km=major_km)
    groups = _path_sets(hour, days, links, month)["groups"]
    rows, cols, pair_of, pairs, vph, observed = [], [], [], [], [], []
    for o, d, per_day, minutes, found in groups:
        p = len(pairs)
        pairs.append((int(o), int(d)))
        vph.append(per_day * expansion)
        observed.append(minutes)
        for path in found:
            r = len(pair_of)
            pair_of.append(p)
            rows.extend([r] * len(path))
            cols.extend(path)

    paths = sp.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(pair_of), len(links.km))
    )
    link_corr_km = sp.csr_matrix(
        (links.km, (np.arange(len(links.km)), links.corridor)),
        shape=(len(links.km), len(links.corridors)),
    )
    return ManhattanNetwork(
        links,
        paths,
        (paths @ link_corr_km).tocsr(),
        np.array(pair_of),
        np.array(vph),
        pairs,
        np.array(observed),
        sensitivity,
        free_mult,
    )


CALIBRATION = RESULTS / "manhattan_calibration.json"


def calibration_path(month: str | None = None) -> Path:
    """The saved calibration: the base one, or one month's."""
    return CALIBRATION if month is None else MONTHS / f"calibration_{month}.json"


NIGHT_HOUR = 4  # the emptiest hour: its travel times are free flow


def _ratio(net: ManhattanNetwork, observed: np.ndarray) -> tuple[float, float]:
    """Trip-weighted mean of modeled and of measured minutes, over the pairs."""
    shares = net.habit()
    w = net.demand
    return float(w @ net.pair_minutes(shares) / w.sum()), float(w @ observed / w.sum())


def calibrate(
    hour: int = 17, days: str = "weekday", month: str | None = None
) -> dict[str, float]:
    """Fit the two numbers the tables leave open, and save them.

    - `free_mult`: scales every link's free-flow time so that, at 4 am, modeled
      trip times match the measured taxi times (door to door, so it also
      absorbs stops at lights and the pickup itself).
    - `expansion`: vehicles per taxi trip, so that at `hour` the modeled slowdown
      over 4 am matches the measured one, pair by pair on average. Taxis and
      for-hire cars are a fraction of traffic; this is that fraction's inverse.

    With `month`, both are fitted to that month's demand table alone.
    """
    night = build(NIGHT_HOUR, days, expansion=1.0, month=month)
    model, measured = _ratio(night, night.observed_min)
    free_mult = measured / model

    peak = build(hour, days, free_mult=free_mult, month=month)
    night_min = {pq: m for pq, m in zip(night.pairs, night.observed_min, strict=True)}
    both = np.array([pq in night_min for pq in peak.pairs])
    target = float(
        peak.demand[both]
        @ peak.observed_min[both]
        / (
            peak.demand[both]
            @ np.array(
                [
                    night_min[pq]
                    for pq, keep in zip(peak.pairs, both, strict=True)
                    if keep
                ]
            )
        )
    )

    def slowdown(expansion: float) -> float:
        net = build_from(peak, expansion)
        shares = net.habit()
        modeled = net.pair_minutes(shares)
        free = net.paths @ net.free_link_min
        free_pair = net._pair_of @ (shares * free)
        return float(
            net.demand[both] @ modeled[both] / (net.demand[both] @ free_pair[both])
        )

    lo, hi = 0.1, 1000.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if slowdown(mid) < target:
            lo = mid
        else:
            hi = mid
    fit = {
        "month": month,
        "hour": hour,
        "days": days,
        "free_mult": round(free_mult, 4),
        "expansion": round(math.sqrt(lo * hi), 4),
        "target_slowdown": round(target, 4),
        "pairs": len(peak.pairs),
        "paths": len(peak.pair),
        "corridors": len(peak.links.corridors),
    }
    out = calibration_path(month)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fit, indent=2) + "\n")
    return fit


def build_from(
    net: ManhattanNetwork, expansion: float, sensitivity: float | None = None
) -> ManhattanNetwork:
    """The same network with demand rescaled to `expansion` (the paths are reused)."""
    base = net.demand / getattr(net, "_expansion", 1.0)
    out = ManhattanNetwork(
        net.links,
        net.paths,
        net.path_km,
        net.pair,
        base * expansion,
        net.pairs,
        net.observed_min,
        net.sensitivity if sensitivity is None else sensitivity,
        net.free_mult,
    )
    out._expansion = expansion  # type: ignore[attr-defined]
    return out


def calibrated(
    hour: int = 17,
    sensitivity: float = 1.0,
    band_km: float = BAND_KM,
    major_km: float = MAJOR_KM,
    month: str | None = None,
) -> ManhattanNetwork:
    """The network at `hour` with the saved calibration (run `calibrate` once first)."""
    fit = json.loads(calibration_path(month).read_text())
    net = build(
        hour,
        fit["days"],
        sensitivity,
        1.0,
        fit["free_mult"],
        band_km,
        major_km,
        month,
    )
    return build_from(net, fit["expansion"])
