"""Write the report's figures as files, for the write-up and the slides.

    python3 -m viz.figures                 # report/figures/*.png
    python3 -m viz.figures --format pdf
    python3 -m viz.figures --talk          # report/figures/talk: larger type, for slides

The same figures `notebooks/report.ipynb` shows, drawn by `viz.charts` from the
tables in `results/`.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from experiments import TRIPS  # noqa: E402
from sim import calibrate  # noqa: E402
from sim.calibrate import RESULTS  # noqa: E402
from viz import charts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--talk", action="store_true", help="larger type and fewer panels, for slides"
    )
    parser.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    args = parser.parse_args()

    def table(name: str) -> pd.DataFrame:
        return pd.read_csv(RESULTS / name)

    out = args.out or Path("report/figures/talk" if args.talk else "report/figures")
    charts.style(12.5 if args.talk else 10)
    curves = table("gap_curves.csv")
    hourly = table("hourly_speeds.csv")
    needed = table("deployments_to_target.csv")
    figures = {
        "speeds": charts.speeds(hourly),
        "volumes": charts.volumes(table("route_volumes.csv")),
        "demand_check": charts.demand_check(hourly, calibrate.loads()),
        "rho_by_hour": charts.rho_by_hour(table("rho_by_hour.csv")),
        "gap_curves": (
            charts.gap_curves(curves, TRIPS, needed, panels=3, panel_width=3.6)
            if args.talk
            else charts.gap_curves(curves, TRIPS, needed)
        ),
        "dimension": charts.dimension(table("dimension.csv")),
        "samples": charts.samples(table("samples.csv")),
        "derandomize": charts.derandomize(table("derandomize.csv")),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(out / f"{name}.{args.format}", dpi=200)
    print(f"{len(figures)} figures -> {out}")


if __name__ == "__main__":
    main()
