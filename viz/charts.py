"""The report's figures, drawn from the tables in `results/`.

`notebooks/report.ipynb` calls these and shows what they return, so the
notebook holds no plotting code of its own. Each function takes the DataFrame
of one results file and returns a matplotlib Figure.

One color per method everywhere, never per rank; ordered quantities (a
sensitivity, a target) take steps of one blue ramp. Gaps are drawn on a
symmetric-log axis because a mixture's gap can be slightly negative.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

METHODS = {
    "retrain": ("Repeated retraining [PZMH20]", "#eb6834"),
    "ogd": ("OGD mixture [FP26]", "#1baf7a"),
    "cutting_plane": ("Cutting-plane mixture [FP]", "#2a78d6"),
}
GROUPS = {"uptown": "#2a78d6", "crosstown": "#eb6834"}
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
INK, SECONDARY, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"


def style(font_size: float = 10) -> None:
    """Matplotlib defaults for every figure here: quiet axes, thin marks.

    Every other text size follows `font_size`; slides want it larger than a page does.
    """
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "font.family": "sans-serif",
            "font.size": font_size,
            "text.color": INK,
            "axes.labelcolor": SECONDARY,
            "axes.titlesize": "large",
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": SECONDARY,
            "ytick.labelcolor": SECONDARY,
            "lines.linewidth": 2,
            "lines.markersize": 6,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
        }
    )


def _gap_axis(ax: Axes, floor: float = 1e-4) -> None:
    ax.set_yscale("symlog", linthresh=floor, linscale=0.5)
    ax.axhline(0, color=AXIS, linewidth=1)


def _end_label(ax: Axes, x: float, y: float, text: str, color: str) -> None:
    """A direct label at a line's end: ink for the words, a mark's color beside it."""
    ax.annotate(
        text,
        (x, y),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize="small",
        color=SECONDARY,
    )
    ax.plot([x], [y], "o", color=color, markersize=5, clip_on=False)


def speeds(hourly: pd.DataFrame) -> Figure:
    """Taxi speed by hour of day, uptown and crosstown, weekdays and weekends."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    for ax, days in zip(axes, ("weekday", "weekend"), strict=True):
        for group, color in GROUPS.items():
            rows = hourly[(hourly["days"] == days) & (hourly["group"] == group)]
            ax.plot(rows["hour"], rows["mph"], color=color, label=group)
        ax.set_title(f"{days.capitalize()}s")
        ax.set_xlabel("Hour of day")
        ax.set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("Taxi speed, mph")
    axes[0].set_ylim(0)
    axes[0].legend(title="Trips running", alignment="left")
    return fig


def volumes(routes: pd.DataFrame) -> Figure:
    """NYSDOT peak-hour volume for each avenue and each numbered street."""
    avenue = ~routes["route"].str.endswith(" St")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.6), width_ratios=[1, 1.6])
    a = routes[avenue].iloc[::-1]
    left.barh(a["route"], a["peak_hour_volume"], height=0.7, color=RAMP[2])
    left.set_title("Avenues")
    left.set_xlabel("Vehicles in the peak hour")
    left.grid(axis="y", visible=False)
    s = routes[~avenue]
    number = s["route"].str.extract(r"(\d+)")[0].astype(int)
    right.bar(number, s["peak_hour_volume"], width=0.7, color=RAMP[2])
    right.set_title("Numbered streets")
    right.set_xlabel("Street")
    right.set_xticks([14, 23, 34, 42, 50, 57])
    right.grid(axis="x", visible=False)
    return fig


def demand_check(hourly: pd.DataFrame, load: np.ndarray) -> Figure:
    """Demand the speeds imply against the taxi trips logged, both as a share of their peak."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    for g, (ax, group) in enumerate(zip(axes, GROUPS, strict=True)):
        rows = hourly[(hourly["days"] == "weekday") & (hourly["group"] == group)]
        trips = rows.sort_values("hour")["trips"].to_numpy()
        ax.plot(
            range(24), load[g] / load[g].max(), color=RAMP[3], label="Implied by speeds"
        )
        ax.plot(range(24), trips / trips.max(), color=MUTED, label="Taxi trips logged")
        ax.set_title(f"{group.capitalize()}, weekdays")
        ax.set_xlabel("Hour of day")
        ax.set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("Share of the day's peak")
    axes[0].legend(loc="lower right")
    return fig


def rho_by_hour(hours: pd.DataFrame) -> Figure:
    """Feedback strength through a weekday, one line per driver sensitivity."""
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    levels = sorted(hours["sensitivity"].unique())
    for level, color in zip(levels, RAMP, strict=False):
        rows = hours[hours["sensitivity"] == level].sort_values("hour")
        ax.plot(rows["hour"], rows["rho"], color=color)
        _end_label(ax, 23, rows["rho"].iloc[-1], f"sensitivity {level:g}", color)
    ax.hlines(1, 0, 23, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_title(
        "Dashed line: rho = 1, above which retraining need not settle",
        fontsize="small",
        fontweight="normal",
        color=SECONDARY,
    )
    ax.set_yscale("log")
    ax.set_xlabel("Hour of a weekday")
    ax.set_ylabel("Feedback strength rho")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(0, 29)
    return fig


def gap_curves(
    curves: pd.DataFrame,
    trips: int,
    baseline: pd.DataFrame,
    panels: int | None = None,
    panel_width: float = 2.6,
) -> Figure:
    """Stability gap against deployments, one panel per feedback strength.

    `panels` keeps that many feedback strengths, spread from weakest to strongest.
    """
    rows = curves[curves["trips"] == trips]
    rhos = sorted(rows["rho"].unique())
    if panels is not None:
        keep = np.unique(np.linspace(0, len(rhos) - 1, panels).round().astype(int))
        rhos = [rhos[i] for i in keep]
    fig, axes = plt.subplots(
        1, len(rhos), figsize=(panel_width * len(rhos), 3.4), sharey=True
    )
    for ax, rho in zip(np.atleast_1d(axes), rhos, strict=True):
        for method, (label, color) in METHODS.items():
            mine = rows[(rows["rho"] == rho) & (rows["method"] == method)]
            median = mine.groupby("k")["gap"].median()
            ax.plot(median.index, median.to_numpy(), color=color, label=label)
        once = baseline[baseline["rho"] == rho]["deploy_once_gap"].iloc[0]
        ax.axhline(
            once, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), label="Deploy once"
        )
        _gap_axis(ax)
        ax.set_xscale("log")
        ax.set_title(f"rho = {rho:.2g}")
        ax.set_xlabel("Deployments")
    np.atleast_1d(axes)[0].set_ylabel("Stability gap, minutes squared")
    np.atleast_1d(axes)[0].legend(loc="lower left", fontsize="small")
    return fig


def targets_table(needed: pd.DataFrame, trips: int) -> pd.DataFrame:
    """Deployments each method needs per target gap; blank where it never gets there."""
    rows = needed[needed["trips"] == trips].copy()
    rows["method"] = rows["method"].map(lambda m: METHODS[m][0])
    rows["rho"] = rows["rho"].round(2)
    table = rows.pivot_table(
        index=["rho", "method"], columns="target", values="deployments", dropna=False
    )
    table = table[sorted(table.columns, reverse=True)]
    table.columns = [f"gap ≤ {t:g}" for t in table.columns]
    return table.astype("Int64").astype(object).where(table.notna(), "never")


def dimension(scaling: pd.DataFrame) -> Figure:
    """Deployments to a target gap against the number of routes the model predicts."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    plane = scaling[scaling["method"] == "cutting_plane"]
    for target, color in zip(
        sorted(plane["target"].unique(), reverse=True), RAMP[1::2], strict=False
    ):
        rows = plane[plane["target"] == target].sort_values("d")
        ax.plot(rows["d"], rows["deployments"], "o-", color=color)
        _end_label(
            ax,
            rows["d"].iloc[-1],
            rows["deployments"].iloc[-1],
            f"cutting plane, gap ≤ {target:g}",
            color,
        )
    descent = scaling[
        (scaling["method"] == "ogd") & (scaling["target"] == 0.1)
    ].sort_values("d")
    color = METHODS["ogd"][1]
    ax.plot(descent["d"], descent["deployments"], "o-", color=color)
    _end_label(
        ax,
        descent["d"].iloc[-1],
        descent["deployments"].iloc[-1],
        "OGD, gap ≤ 0.1",
        color,
    )
    ax.set_xlabel("Routes the model predicts (d)")
    ax.set_ylabel("Deployments needed")
    ax.set_xlim(0, 96)
    ax.set_ylim(0)
    return fig


def samples(found: pd.DataFrame, k: int = 600) -> Figure:
    """The gap after k deployments against trips per deployment, per method."""
    last = found[found["k"] == k]
    rhos = sorted(last["rho"].unique())
    fig, axes = plt.subplots(1, len(rhos), figsize=(4.6 * len(rhos), 3.4), sharey=True)
    for ax, rho in zip(np.atleast_1d(axes), rhos, strict=True):
        for method, (label, color) in METHODS.items():
            mine = last[(last["rho"] == rho) & (last["method"] == method)]
            median = mine.groupby("trips")["gap"].median()
            ax.plot(median.index, median.to_numpy(), "o-", color=color, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"rho = {rho:.2g}")
        ax.set_xlabel("Trips per deployment")
    np.atleast_1d(axes)[0].set_ylabel(f"Stability gap after {k} deployments")
    np.atleast_1d(axes)[0].legend(fontsize="small", loc="upper right")
    return fig


def budget(found: pd.DataFrame, target: float) -> pd.DataFrame:
    """Deployments and total trips each method needs to hold a gap of `target`."""
    rows = []
    for (rho, trips, method), mine in found.groupby(["rho", "trips", "method"]):
        gap = mine.groupby("k")["gap"].median().sort_index()
        above = gap[gap > target]
        if len(above) == 0:
            k = float(gap.index[0])
        elif above.index[-1] == gap.index[-1]:
            k = float("nan")
        else:
            k = float(gap.index[gap.index > above.index[-1]][0])
        rows.append(
            {
                "rho": round(rho, 2),
                "trips per deployment": trips,
                "method": METHODS[method][0],
                "deployments": k,
                "total trips (millions)": k * trips / 1e6,
            }
        )
    table = pd.DataFrame(rows).pivot_table(
        index=["rho", "trips per deployment"],
        columns="method",
        values=["deployments", "total trips (millions)"],
        dropna=False,
    )
    return table.round(2)


def derandomize(sweep: pd.DataFrame) -> Figure:
    """The mixture and its mean as feedback grows: stability, spread, ETA error."""
    panels = (
        ("mean_gap", "Gap of the mean model"),
        ("spread", "Model spread (min)"),
        ("mixture_eta_rms", "ETA error (min)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (column, title) in zip(axes, panels, strict=True):
        for method in ("cutting_plane", "ogd"):
            label, color = METHODS[method]
            rows = sweep[sweep["method"] == method].sort_values("rho")
            ax.plot(
                rows["rho"], rows[column], "o-", color=color, label=label, markersize=4
            )
        ax.axvline(1, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xscale("log")
        # A single model's gap is never negative, so a plain log axis will do.
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Feedback strength rho")
    # Below the panels: every corner of every panel has a line through it.
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        fontsize="small",
    )
    return fig


# Where each timed run of a job happened, by the label in its file name.
PLACES = {
    "": "Laptop, mrjob inline (one process)",
    "hadoop": "Laptop, single-node Hadoop (YARN)",
    "dataproc": "NYU Dataproc cluster",
    "dataproc_all": "NYU Dataproc cluster, taxis and Uber/Lyft",
}


def trip_job_runs(results: Path) -> pd.DataFrame:
    """Every recorded run of `jobs.trip_speeds`: where, how many trips, how long."""
    rows = []
    for label, place in PLACES.items():
        path = results / f"trip_cleaning{'_' + label if label else ''}.json"
        if not path.exists():
            continue
        run = json.loads(path.read_text())
        rows.append(
            {
                "where": place,
                "trips read": run["trips_read"],
                "kept (Midtown, plausible)": run["counters"].get("kept", 0),
                "seconds": run["seconds"],
                "trips per second": round(run["trips_read"] / run["seconds"]),
            }
        )
    return pd.DataFrame(rows).set_index("where")


def deployment_job_runs(results: Path) -> pd.DataFrame:
    """Every recorded run of the methods with one `jobs.route_times` job per deployment."""
    frames = []
    for label, place in PLACES.items():
        path = results / f"mapreduce_runs{'_' + label if label else ''}.csv"
        if path.exists():
            frame = pd.read_csv(path)
            frame.insert(0, "where", place)
            frames.append(frame)
    runs = pd.concat(frames)
    runs["method"] = runs["method"].map(lambda m: METHODS[m][0])
    # No gap here: the Hadoop runs are a few deployments each, only to time the job.
    columns = [
        "where",
        "method",
        "deployments",
        "trips_total",
        "seconds_per_job",
        "job_seconds",
    ]
    return (
        runs[columns]
        .round({"seconds_per_job": 2, "job_seconds": 0})
        .set_index(["where", "method"])
    )
