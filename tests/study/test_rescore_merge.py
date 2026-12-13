import json

from experiments.rescore_merge import merge


def _line(table, **r):
    return f'"{table}"\t' + json.dumps([table, r])


def _curve(method, seed, s, k, gap):
    return _line(
        "gap_curves.csv",
        month="2024-01", hour=8, sensitivity=s, method=method, seed=seed, k=k, gap=gap,
    )


def test_merge_replaces_only_rescored_exact_cutting_plane_curves():
    old = [
        _curve("cutting_plane", "exact", 8.0, 1, 1.0),
        _curve("cutting_plane", "exact", 8.0, 2, 0.5),
        _curve("cutting_plane", "exact", 4.0, 1, 0.9),  # not re-scored: kept
        _curve("cutting_plane", 0, 8.0, 1, 0.8),  # sampled: kept
        _curve("ogd", "exact", 8.0, 1, 0.7),  # other method: kept
        _line("derandomize.csv", month="2024-01", hour=8, sensitivity=8.0),
    ]
    new = [_curve("cutting_plane", "exact", 8.0, 1, 0.4)]
    rows, dropped = merge(old, new)
    assert dropped == 2
    assert rows == old[2:] + new
