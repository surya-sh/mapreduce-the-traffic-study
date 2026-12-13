"""Merge re-scored cutting-plane curves into a finished run's tables.

    python3 -m experiments.rescore_merge <run dir> <out dir> <re-scored rows.jsonl>...

The rows are what `experiments.rescore` saves (one `[table, row]` per line, gap curves
only). Every (month, hour, sensitivity) exact cutting-plane curve that has re-scored rows
loses its old rows in the run's `grid_rows.jsonl`; the re-scored rows take their place,
and `experiments.grid.combine` rewrites the tables (gap curves, deployments to target,
derandomization) in <out dir>. Curves without re-scored rows are kept as they were.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import experiments.grid as g


def _value(line: str) -> list:
    return json.loads(line.split("\t", 1)[-1])  # mrjob lines are key<TAB>value


def _key(r: dict) -> tuple:
    return (r["month"], int(r["hour"]), float(r["sensitivity"]))


def merge(grid_rows: list[str], new: list[str]) -> tuple[list[str], int]:
    """The run's rows with every re-scored curve replaced; and the rows dropped."""
    assert all(_value(ln)[0] == "gap_curves.csv" for ln in new)
    redo = Counter(_key(_value(ln)[1]) for ln in new)
    kept, dropped = [], 0
    for ln in grid_rows:
        if not ln.strip():
            continue
        table, r = _value(ln)
        if (
            table == "gap_curves.csv"
            and r["method"] == "cutting_plane"
            and str(r["seed"]) == "exact"
            and _key(r) in redo
        ):
            dropped += 1
            continue
        kept.append(ln)
    return kept + new, dropped


def main() -> None:
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    new = [ln for f in sys.argv[3:] for ln in Path(f).read_text().splitlines() if ln.strip()]
    rows, dropped = merge((run / "grid_rows.jsonl").read_text().splitlines(), new)
    out.mkdir(parents=True, exist_ok=True)
    g.combine(rows, out)
    curves = len({_key(_value(ln)[1]) for ln in new})
    print(f"{curves} curves re-scored: dropped {dropped} rows, added {len(new)}")


if __name__ == "__main__":
    main()
