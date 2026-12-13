"""Writes notebooks/manhattan.ipynb (cells only; nbconvert executes it)."""

import sys

import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# MapReduce the Traffic: all of Manhattan

The same study as `report.ipynb`, on all of Manhattan's real road network instead of Midtown's
grid. The model, the methods and the experiments are unchanged; what changes is the world they run
in. Every number comes from `results/manhattan/` and the other tables in `results/`, written by
`python3 -m experiments --region manhattan` and the cluster runs in `results/overnight/`.
""")

code("""
import json
import logging
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "requirements.txt").exists())
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from experiments import TRIPS
from sim import manhattan
from sim.problem import Problem
from viz import charts

logging.getLogger("mrjob").setLevel(logging.ERROR)
pd.set_option("display.float_format", "{:,.3g}".format)
charts.style()
RESULTS = ROOT / "results"
HERE = RESULTS / "manhattan"


def table(name):
    return pd.read_csv(HERE / name)
""")

md("""
## 1. The network

| Piece | Source | Size |
|---|---|---|
| Roads | OpenStreetMap drivable roads in Manhattan (`ingest.network`) | 13,578 directed links |
| Zones | TLC taxi zones (`ingest.manhattan_zones`) | 66, three access junctions each |
| Demand and travel times | `jobs.od_demand` over TLC trips | hourly, zone to zone |
| The model's parameters | links grouped into corridors (`sim.manhattan`) | 181 |

The ETA model predicts one pace (minutes per km) per corridor: each major road split by direction
and into 4 km bands along the island, plus pooled local streets. A zone pair's trips start at three
access points spread over each zone and choose among up to three real routes each.
""")

code("""
runs = {
    "taxi, laptop (inline)": json.loads((RESULTS / "od_demand_run.json").read_text()),
    "taxi + Uber/Lyft, Dataproc": json.loads((RESULTS / "od_demand_run_dataproc_all.json").read_text()),
}
pd.DataFrame(
    {
        name: {
            "trips read": r["trips_read"],
            "kept (between two Manhattan zones)": r["counters"]["kept"],
            "share kept": r["counters"]["kept"] / r["trips_read"],
            "zone-pair-hour rows": r["rows"],
            "seconds": r["seconds"],
        }
        for name, r in runs.items()
    }
).T
""")

md("""
Far more of the data is usable than in Midtown: 72% of taxi trips run between two Manhattan zones,
against 16.5% between two Midtown zones. With Uber and Lyft the cluster job reads 73 million trips
in about three and a half minutes.

## 2. Calibration

Two numbers are fitted (`sim.manhattan.calibrate`): a free-flow multiplier, so 4 am trip times
match the measured ones, and a demand expansion (vehicles per taxi trip), so the 5 pm slowdown over
4 am matches. Everything else comes from the tables.
""")

code("""
fit = json.loads((RESULTS / "manhattan_calibration.json").read_text())
net = manhattan.calibrated(17, 4.0)
shares = net.habit()
modeled = net.pair_minutes(shares)
w = net.demand
print(json.dumps(fit, indent=1))
print(f"trip-weighted mean minutes: modeled {w @ modeled / w.sum():.1f}, measured {w @ net.observed_min / w.sum():.1f}")
print(f"correlation over zone pairs: {np.corrcoef(modeled, net.observed_min)[0, 1]:.2f}")
""")

md("""
## 3. Feedback strength through the day
""")

code("""
hours = table("rho_by_hour.csv")
charts.rho_by_hour(hours);
""")

md("""
## 4. RQ1: deployments to a target
""")

code("""
needed = table("deployments_to_target.csv")
charts.gap_curves(table("gap_curves.csv"), TRIPS, needed);
""")

code("""
charts.targets_table(needed, TRIPS)
""")

code("""
charts.targets_table(needed, 0)
""")

code("""
charts.dimension(table("dimension.csv"));
""")

md("""
## 5. RQ2: samples against deployments
""")

code("""
found = table("samples.csv")
charts.samples(found, k=int(found["k"].max()));
""")

code("""
charts.budget(found, 0.01)
""")

md("""
## 6. RQ3: where derandomizing breaks
""")

code("""
sweep = table("derandomize.csv")
charts.derandomize(sweep);
""")

code("""
sweep.pivot_table(index="rho", columns="method", values=["mean_gap", "spread", "support"]).round(5)
""")

md("""
## 7. On the cluster

Each method ran with every deployment a real `route_times` MapReduce job on Dataproc, the three
side by side, 100,000 trip records per deployment.
""")

code("""
frames = [pd.read_csv(p) for p in sorted(HERE.glob("mapreduce_runs_dataproc_*.csv"))]
cluster = pd.concat(frames)
cluster["hours"] = cluster["wall_seconds"] / 3600
cluster[["method", "deployments", "trips_total", "seconds_per_job", "hours", "gap"]].set_index("method")
""")
nb.cells = cells
nbf.write(nb, out)
print(f"{len(cells)} cells -> {out}")
