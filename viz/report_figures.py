"""The final report's Manhattan figures, drawn from one cluster run's tables.

    python3 -m viz.report_figures --run results/overnight/on1128 --out report/figures/manhattan

`cost_vs_rho.png` comes from the 83-month run and the feedback sweep (`--wide`, `--sweep`).

Every figure takes medians over the run's months and uses the exact response
(no sampling noise) unless its caption says otherwise. The run's manifest names
the commit that produced the tables; the report cites it next to each figure.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from viz.charts import METHODS, MUTED, RAMP, SECONDARY, _gap_axis, style

SETTINGS = [(8, 1), (8, 4), (17, 1), (17, 4)]


def rho(curves: pd.DataFrame) -> plt.Figure:
    """Feedback strength per month, by hour and driver sensitivity."""
    per_month = curves.drop_duplicates(["month", "hour", "sensitivity"])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    hours = sorted(per_month.hour.unique())
    for i, sens in enumerate(sorted(per_month.sensitivity.unique())):
        for j, hour in enumerate(hours):
            vals = per_month[
                (per_month.hour == hour) & (per_month.sensitivity == sens)
            ].rho
            x = j + (i - 0.5) * 0.28
            jitter = np.linspace(-0.07, 0.07, len(vals))
            ax.scatter(
                x + jitter,
                vals,
                s=12,
                color=RAMP[1 + 2 * i],
                alpha=0.85,
                label=f"sensitivity {sens:g}" if j == 0 else None,
            )
    ax.axhline(1, color=MUTED, linestyle="--", linewidth=1)
    ax.text(
        len(hours) - 0.62, 1.15, "ρ = 1", color=SECONDARY, fontsize="small", ha="right"
    )
    ax.set_yscale("log")
    ax.set_xticks(range(len(hours)), [f"{h}:00" for h in hours])
    ax.set_ylabel("feedback strength ρ")
    ax.legend(loc="lower right")
    return fig


def gap_curves(curves: pd.DataFrame) -> plt.Figure:
    """Stability gap against deployments, median over months, peak-hour settings."""
    exact = curves[curves.seed == "exact"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
    for ax, (hour, sens) in zip(axes, SETTINGS):
        sub = exact[(exact.hour == hour) & (exact.sensitivity == sens)]
        med_rho = sub.drop_duplicates("month").rho.median()
        for method, (label, color) in METHODS.items():
            line = sub[sub.method == method].groupby("k").gap.median()
            ax.plot(line.index, line.values, color=color, label=label)
        _gap_axis(ax, floor=1e-4)
        ax.set_xscale("log")
        ax.set_title(
            f"{hour}:00, sensitivity {sens:g} (ρ ≈ {med_rho:.1f})", fontsize="medium"
        )
        ax.set_xlabel("deployments k")
    axes[0].set_ylabel("stability gap (min²)")
    axes[0].legend(loc="lower left", fontsize="small")
    return fig


def deployments(targets: pd.DataFrame, target: float = 0.001) -> plt.Figure:
    """Deployments to a stability gap of `target`, median and range over months."""
    sub = targets[(targets.trips == 0) & (targets.target == target)]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    width = 0.26
    for i, (method, (label, color)) in enumerate(METHODS.items()):
        for j, (hour, sens) in enumerate(SETTINGS):
            vals = sub[
                (sub.method == method) & (sub.hour == hour) & (sub.sensitivity == sens)
            ].deployments
            x = j + (i - 1) * width
            if vals.isna().all():
                ax.text(
                    x,
                    3,
                    "never",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    color=color,
                    fontsize="small",
                )
                continue
            med = vals.median()
            ax.bar(
                x,
                med,
                width * 0.9,
                color=color,
                label=label if label not in ax.get_legend_handles_labels()[1] else None,
            )
            ax.vlines(x, vals.min(), vals.max(), color=SECONDARY, linewidth=1)
            ax.text(
                x,
                vals.max() * 1.12,
                f"{med:.0f}",
                ha="center",
                fontsize="x-small",
                color=SECONDARY,
            )
    ax.set_yscale("log")
    ax.set_ylim(1, 4000)
    ax.set_xticks(range(len(SETTINGS)), [f"{h}:00, sens. {s:g}" for h, s in SETTINGS])
    ax.set_ylabel(f"deployments to gap ≤ {target:g}")
    ax.legend(loc="upper left", fontsize="small")
    return fig


def mapreduce(runs: pd.DataFrame) -> plt.Figure:
    """Verified MapReduce runs on the cluster against the same method in memory."""
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    months = sorted(runs.month.unique())
    for i, (method, (label, color)) in enumerate(METHODS.items()):
        sub = runs[runs.method == method].set_index("month").loc[months]
        x = np.arange(len(months)) + (i - 1) * 0.22
        ax.scatter(x, sub.gap, color=color, s=36, label=f"{label}, cluster", zorder=3)
        ax.scatter(
            x,
            sub.gap_in_memory,
            facecolors="none",
            edgecolors=color,
            s=70,
            linewidths=1.2,
            zorder=2,
        )
    ax.scatter(
        [],
        [],
        facecolors="none",
        edgecolors=SECONDARY,
        s=70,
        label="same method, in memory",
    )
    ax.set_yscale("log")
    ax.set_xticks(range(len(months)), months)
    ax.set_ylabel("stability gap (min²)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize="x-small")
    return fig


def cost_vs_rho(runs: dict[str, pd.DataFrame], target: float = 0.001) -> plt.Figure:
    """Deployments to `target` against ρ, one point per (month, peak hour, sensitivity).

    `runs` maps a run's deployment limit (as a label) to its deployments_to_target table.
    A setting that never reaches the target is drawn hollow at its run's limit.
    """
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for method in ("ogd", "cutting_plane"):
        label, color = METHODS[method]
        first = True
        for limit, t in runs.items():
            sub = t[
                (t.trips == 0)
                & (t.target == target)
                & (t.method == method)
                & (t.hour != 3)
            ]
            hit = sub[sub.deployments.notna()]
            miss = sub[sub.deployments.isna()]
            ax.scatter(
                hit.rho, hit.deployments, s=6, color=color, alpha=0.35, linewidths=0,
                label=label if first else None,
            )
            ax.scatter(
                miss.rho, [float(limit)] * len(miss), s=14, facecolors="none",
                edgecolors=color, linewidths=0.8,
            )
            first = False
    ax.set_yscale("log")
    ax.set_xlabel("feedback strength ρ")
    ax.set_ylabel(f"deployments to gap ≤ {target:g}")
    ax.legend(loc="upper left", fontsize="small", markerscale=2.5)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=Path("results/overnight/on1128"))
    parser.add_argument("--out", type=Path, default=Path("report/figures/manhattan"))
    parser.add_argument("--wide", default="results/overnight/2d1201", help="83-month run")
    parser.add_argument("--sweep", default="results/overnight/sw1209", help="feedback sweep")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    curves = pd.read_csv(args.run / "gap_curves.csv.gz", dtype={"seed": str})
    figures = {
        "rho": rho(curves),
        "gap_curves": gap_curves(curves),
        "deployments": deployments(pd.read_csv(args.run / "deployments_to_target.csv")),
        "mapreduce": mapreduce(pd.read_csv(args.run / "mapreduce_runs.csv")),
    }
    sweep = {
        str(limit): pd.read_csv(Path(run) / "deployments_to_target.csv")
        for run, limit in ((args.wide, 1800), (args.sweep, 4000))
        if (Path(run) / "deployments_to_target.csv").exists()
    }
    if sweep:
        figures["cost_vs_rho"] = cost_vs_rho(sweep)
    for name, fig in figures.items():
        fig.savefig(args.out / f"{name}.png", dpi=200)
        print(args.out / f"{name}.png")


if __name__ == "__main__":
    main()
