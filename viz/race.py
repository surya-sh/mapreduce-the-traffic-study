"""The race to stable: OGD against the cutting plane as drivers react harder.

    python3 -m viz.race --run data/cluster/2d1201/mrt/results/overnight/2d1201
    python3 -m viz.race --run <run dir> --run <another run dir>   # rounds from both

Writes data/viz/race.html (self-contained, opens from disk). Each round is one
sensitivity. Each runner is one (month, peak hour) setting of a run; it crosses
the finish line at the deployment where its exact-response gap first reaches
0.001 (`deployments_to_target.csv`). A runner still short of it at the run's
deployment limit did not finish. Rounds are sorted by sensitivity; a sensitivity
present in more than one run comes from the last run given.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

from experiments import MANHATTAN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "viz" / "race.html"
PEAKS = (8, 17)
TARGET = 0.001
METHODS = ("ogd", "cutting_plane")


def _limit(run: Path) -> int:
    """Deployments each exact grid unit was given in this run."""
    manifest = json.loads((run / "manifest.json").read_text())
    override = manifest.get("grid_deployments_override") or manifest.get(
        "settings", {}
    ).get("grid_deployments_override")
    return int(override or MANHATTAN.exact_deployments)


def rounds(runs: list[Path]) -> list[dict]:
    by_s: dict[float, dict] = {}
    for run in runs:
        limit = _limit(run)
        rows: dict[tuple, dict] = {}
        with (run / "deployments_to_target.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                if (
                    r["trips"] != "0"
                    or int(r["hour"]) not in PEAKS
                    or r["method"] not in METHODS
                    or float(r["target"]) != TARGET
                ):
                    continue
                s = float(r["sensitivity"])
                key = (s, r["month"], int(r["hour"]))
                d = r["deployments"]
                done = d not in ("", "nan") and float(d) <= limit
                row = rows.setdefault(key, {"rho": float(r["rho"])})
                row[r["method"]] = int(float(d)) if done else None
        for s in sorted({k[0] for k in rows}):
            runners = [
                {"m": m, "h": h, "o": v.get("ogd"), "c": v.get("cutting_plane")}
                for (s2, m, h), v in sorted(rows.items())
                if s2 == s and "ogd" in v and "cutting_plane" in v
            ]
            by_s[s] = {
                "s": s,
                "limit": limit,
                "rho": round(statistics.median(rows[k]["rho"] for k in rows if k[0] == s), 2),
                "run": run.name,
                "runners": runners,
            }
    return [by_s[s] for s in sorted(by_s)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    data = rounds(args.run)
    commits = {
        r.name: json.loads((r / "manifest.json").read_text()).get("commit", "")[:7]
        for r in args.run
    }
    page = (Path(__file__).parent / "race.html").read_text()
    page = page.replace("__DATA__", json.dumps({"rounds": data, "commits": commits}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    n = sum(len(r["runners"]) for r in data)
    print(f"wrote {args.out}: {len(data)} rounds, {n} runners")


if __name__ == "__main__":
    main()
