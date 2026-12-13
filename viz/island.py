"""The four-run demo on all of Manhattan, drawn on its real road links.

    python3 -m viz.island                 # writes data/viz/manhattan.html
    python3 -m viz.island --open          # and opens it from the viz-server process
    python3 -m viz.island --month 2025-02 # one month's network: data/viz/manhattan_2025-02.html

Unlike the Midtown page (`viz.maplibre`), the colored lines are this project's
own OSM links (`results/manhattan_links.geojson`), each colored by:

- **ETA error**: how far its corridor's predicted pace is from the pace the
  corridor then runs at, relative to that pace: green when right, yellow at
  20% off, red at `ERROR_SCALE` (50%) and over. The model predicts corridors, so a corridor's links share it.
- **Congestion**: its own BPR slowdown, 1 - free-flow time / time.

Frames are deployment periods: every one of the first `DENSE`, then every
`EVERY`-th, then the handed-over result. A frame's levels are packed as one
character per link or corridor so the page stays a few MB.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from jinja2 import Template

from experiments import TRIPS, sampled
from sim import manhattan
from sim.methods import Trace, cutting_plane, deploy_once, ogd, retrain
from sim.problem import Problem
from viz.demo import open_page

MAPLIBRE = "https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl"
STYLE = "https://tiles.openfreemap.org/styles/dark"
ERROR_SCALE = 0.5  # relative pace error drawn as the hottest color
DENSE, EVERY, HOLD = 20, 10, 30
LEVELS = "".join(chr(c) for c in range(48, 48 + 64))  # 64 levels, '0' upward, JSON-safe


def pack(levels: np.ndarray) -> str:
    return "".join(LEVELS[i] for i in np.rint(np.clip(levels, 0, 1) * 63).astype(int))


def shown(learn: int) -> list[int]:
    """Which deployments get a frame."""
    return sorted(
        {*range(1, min(DENSE, learn) + 1), *range(EVERY, learn + 1, EVERY), learn}
    )


def frames(
    p: Problem,
    net: manhattan.ManhattanNetwork,
    trace: Trace,
    learn: int,
    rng: np.random.Generator,
):
    eta, jam, captions = [], [], []

    def show(theta: np.ndarray, what: str, gap: float) -> None:
        shares = net.respond(theta)
        real = net.times(shares)
        eta.append(pack(np.abs(theta - real) / real / ERROR_SCALE))
        jam.append(pack(net.link_congestion(shares)))
        rms = float(
            np.sqrt(np.mean((net.path_times(theta) - net.path_times(real)) ** 2))
        )
        captions.append(
            f"{what} · trip ETAs off by {rms:.1f} min (RMS) · gap {gap:.2g}"
        )

    habit = net.habit()
    eta.append(pack(np.zeros(p.d)))
    jam.append(pack(net.link_congestion(habit)))
    captions.append("No model yet: drivers follow habit")
    for k in shown(learn):
        if trace.kind == "first":
            show(trace.models[0], "Deployment 1", p.gap(*trace.output()))
        else:
            used = min(k, trace.deployments)
            show(
                trace.models[used - 1], f"Deployment {used}", p.gap(*trace.output(used))
            )
    weights, models = trace.output()
    gap = p.gap(weights, models)
    for k in range(HOLD):
        if trace.kind == "first":
            show(models[0], "Deployment 1", gap)
        elif trace.kind == "next":
            at = min(learn + k, trace.deployments - 1)
            show(trace.models[at], f"Deployment {at + 1}", p.gap(*trace.output(at + 1)))
        else:
            pick = rng.choice(len(weights), p=weights)
            show(
                models[pick],
                f"Mixture of {np.count_nonzero(weights)} models, {trace.deployments} deployments",
                gap,
            )
    return {"title": trace.name, "eta": eta, "jam": jam, "captions": captions}


def links_geojson() -> dict:
    """A slim copy of the links for the page: line, corridor, and whether it is a major road."""
    major = {"motorway", "trunk", "primary", "secondary"}
    source = json.loads(manhattan.LINKS.read_text())["features"]
    features = [
        {
            "type": "Feature",
            "properties": {"i": i, "m": int(f["properties"]["highway"] in major)},
            "geometry": f["geometry"],
        }
        for i, f in enumerate(source)
    ]
    return {"type": "FeatureCollection", "features": features}


_PAGE = Template(Path(__file__).with_name("island.html.j2").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--month", default=None, help="YYYY-MM: that month's network (ingest.months)"
    )
    parser.add_argument(
        "--deployments", type=int, default=1200, help="learning deployments per method"
    )
    parser.add_argument("--sensitivity", type=float, default=4.0)
    parser.add_argument("--hour", type=int, default=17)
    parser.add_argument("--trips", type=int, default=TRIPS)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        name = "manhattan" if args.month is None else f"manhattan_{args.month}"
        args.out = Path(f"data/viz/{name}.html")

    net = manhattan.calibrated(args.hour, args.sensitivity, month=args.month)
    p = Problem.of(net, 0.4)
    learn, total = args.deployments, args.deployments + HOLD
    traces = [
        deploy_once(p, sampled(p, args.trips, 0)),
        retrain(p, sampled(p, args.trips, 0), total),
        ogd(p, sampled(p, args.trips, 0), learn),
        cutting_plane(p, sampled(p, args.trips, 0), learn),
    ]
    print(f"rho = {p.rho():.2f}, d = {p.d}")
    for t in traces:
        print(f"{t.name}: {t.deployments} deployments, gap {p.gap(*t.output()):.3g}")
    rng = np.random.default_rng(0)
    runs = [frames(p, net, t, learn, rng) for t in traces]
    labels = (
        ["Before"]
        + [f"Deployment {k}" for k in shown(learn)]
        + [f"After {k}" for k in range(1, HOLD + 1)]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "frames": labels,
        "corridorOf": net.links.corridor.tolist(),
        "runs": runs,
    }
    args.out.write_text(
        _PAGE.render(
            title="One ETA model, four ways to deploy it: Manhattan"
            + ("" if args.month is None else f", {args.month}"),
            maplibre=MAPLIBRE,
            style=STYLE,
            fps=args.fps,
            error_scale=ERROR_SCALE,
            data_json=json.dumps(data, separators=(",", ":")),
            # Inlined, not fetched: a page opened from disk (file://) may not fetch files.
            links_json=json.dumps(links_geojson(), separators=(",", ":")),
            note=(
                f"All of Manhattan on its OpenStreetMap roads, calibrated on TLC trips ({args.hour}:00 on a "
                f"weekday{'' if args.month is None else ', ' + args.month}). The model predicts a pace for each of {p.d} corridors; how drivers react is "
                "simulated. ETA error: how far a corridor's predicted pace is from the pace it then runs at."
            ),
        )
    )
    size = args.out.stat().st_size / 1e6
    print(f"{len(labels)} frames -> {args.out} ({size:.1f} MB)")
    if args.open:
        open_page(args.out)


if __name__ == "__main__":
    main()
