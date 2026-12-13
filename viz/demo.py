"""The side-by-side demo: one ETA model deployed four ways in Midtown.

    python3 -m viz                  # writes data/viz/demo.html
    python3 -m viz --open           # and opens it from the viz-server process

The page is served by the shell's `viz-server` process (see viz.nix) at
http://127.0.0.1:8765/demo.html.

Every avenue (and Broadway) is a route for uptown trips and every numbered
street a route for crosstown trips. The network is the one calibrated on NYSDOT
counts and TLC taxi speeds (`sim.calibrate`) when `results/` has its tables,
the toy one otherwise. Each frame is one deployment period, after drivers have
adapted to the model shown. After the learning deployments each method deploys
what it would hand over: retraining keeps retraining, and the two mixture
methods draw one of their models at random each period.

The page opens colored by ETA error: how far the deployed model's predicted
time for a street is from the time that street then takes. That is what
separates the methods. A toggle switches to congestion, which barely differs
between them: a stable model is right about the traffic, not a cure for it.
"""

import argparse
import socket
import webbrowser
from pathlib import Path

import numpy as np

from experiments import HOUR, TRIPS, problem, sampled
from sim import calibrate
from sim.methods import Trace, cutting_plane, deploy_once, ogd, retrain
from sim.midtown import routes
from sim.problem import Problem
from viz.maplibre import CONGESTION, HEAT, RunFrames, View, write_page

# Where viz.nix's viz-server process serves data/viz.
SERVER = ("127.0.0.1", 8765)
WARMUP = 3  # frames before any model is deployed
ERROR_SCALE = 10.0  # minutes of ETA error drawn as the hottest color
ETA_ERROR = View("ETA error", ("ETA right", "5 min off", "10+ min off"), tuple(HEAT))


def run_frames(
    p: Problem, trace: Trace, learn: int, hold: int, rng: np.random.Generator
) -> RunFrames:
    """One run's frames: habit, the learning deployments, then what it hands over."""
    net = p.net
    congestion = [net.congestion(net.habit())] * WARMUP
    error = [np.zeros(p.d)] * WARMUP  # no model yet, so no ETA to be wrong
    captions = ["No model yet: drivers follow habit"] * WARMUP

    def show(theta: np.ndarray, what: str, gap: float) -> None:
        congestion.append(net.congestion(net.respond(theta)))
        miss = np.abs(theta - p.mean(theta))
        error.append(np.minimum(miss / ERROR_SCALE, 1.0))
        rms = float(np.sqrt(np.mean(miss**2)))
        captions.append(f"{what} · ETA off by {rms:.1f} min · gap {gap:.2g}")

    for k in range(1, learn + 1):
        if trace.kind == "first":
            show(trace.models[0], "Deployment 1", p.gap(*trace.output()))
        else:
            used = min(k, trace.deployments)
            show(
                trace.models[used - 1], f"Deployment {used}", p.gap(*trace.output(used))
            )

    weights, models = trace.output()
    gap = p.gap(weights, models)
    for k in range(hold):
        if trace.kind == "first":
            show(models[0], "Deployment 1", gap)
        elif trace.kind == "next":  # retraining never stops redeploying
            at = min(learn + k, trace.deployments - 1)
            show(trace.models[at], f"Deployment {at + 1}", p.gap(*trace.output(at + 1)))
        else:
            pick = rng.choice(len(weights), p=weights)
            show(
                models[pick],
                f"Mixture of {np.count_nonzero(weights)} models, {trace.deployments} deployments",
                gap,
            )
    levels = {ETA_ERROR.name: np.array(error), CONGESTION.name: np.array(congestion)}
    return RunFrames(trace.name, levels, captions)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=Path("data/viz/demo.html"))
    parser.add_argument(
        "--deployments", type=int, default=300, help="learning deployments per method"
    )
    parser.add_argument(
        "--hold", type=int, default=40, help="periods of the handed-over result"
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        default=1.0,
        help="how hard drivers chase predictions",
    )
    parser.add_argument("--hour", type=int, default=HOUR, help="hour of a weekday")
    parser.add_argument(
        "--trips", type=int, default=TRIPS, help="trip records per deployment"
    )
    parser.add_argument("--fps", type=float, default=6.0, help="frames per second")
    parser.add_argument(
        "--open", action="store_true", help="open the page from the viz-server process"
    )
    args = parser.parse_args()

    p = problem(args.hour, args.sensitivity)
    learn, total = args.deployments, args.deployments + args.hold
    traces = [
        deploy_once(p, sampled(p, args.trips, 0)),
        retrain(p, sampled(p, args.trips, 0), total),
        ogd(p, sampled(p, args.trips, 0), learn),
        cutting_plane(p, sampled(p, args.trips, 0), learn),
    ]
    print(f"feedback strength rho = {p.rho():.2f}")
    for trace in traces:
        print(
            f"{trace.name}: {trace.deployments} deployments, "
            f"stability gap {p.gap(*trace.output()):.3g}"
        )

    rng = np.random.default_rng(0)
    frames = (
        ["Before"] * WARMUP
        + [f"Period {k}" for k in range(1, learn + 1)]
        + [f"After {k}" for k in range(1, args.hold + 1)]
    )
    source = (
        "The network is calibrated on NYSDOT counts and TLC taxi speeds"
        if calibrate.available()
        else "Toy network"
    )
    write_page(
        args.out,
        [(r.label, r.osm_names, r.group) for r in routes()],
        frames,
        [run_frames(p, trace, learn, args.hold, rng) for trace in traces],
        title="One ETA model, four ways to deploy it",
        note=f"{source} ({args.hour}:00 on a weekday); how drivers react to a prediction is "
        "simulated. Each frame is one deployment period. ETA error is how far the deployed "
        "model's time for a street is from the time that street then takes. Gap is the "
        "stability gap: zero means no single model would have predicted this traffic better. "
        "Switch to congestion to see that stable is not the same as green.",
        fps=args.fps,
        views=(ETA_ERROR, CONGESTION),
    )
    print(f"{len(frames)} frames -> {args.out}")
    if args.open:
        open_page(args.out)


def open_page(page: Path) -> None:
    """Open the page from viz-server, or say how to start it."""
    try:
        socket.create_connection(SERVER, timeout=1).close()
    except OSError:
        print(
            "viz-server is not running: start it in another terminal with `viz-server`"
            " (inside `nix develop`), then open the page again."
        )
        return
    url = f"http://{SERVER[0]}:{SERVER[1]}/{page.name}"
    print(f"Opening {url}")
    webbrowser.open(url)


if __name__ == "__main__":
    main()
