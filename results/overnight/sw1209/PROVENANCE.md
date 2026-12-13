# Cluster sweep `sw1209`

Stronger feedback than `2d1201`: 24 months (2024-01 to 2025-12) × 8:00 and 17:00 × driver
sensitivities 8, 12, 16, 24, 32, exact response only (`--seeds 0`, hence `seeds: []` in the
manifest), up to 4,000 deployments per curve. Grid stage only, on the course's Dataproc
cluster. Times are UTC.

## What is here

| File | What |
|---|---|
| `manifest.json` | Settings, input checksums, stage time, commit (`3bab9e3`) |
| `gap_curves.csv.gz`, `deployments_to_target.csv`, `derandomize.csv` | The grid's tables, with the re-scored cutting-plane curves merged in (below) |
| `deployments_to_target.before_rescore.csv` | The same table as the cluster wrote it |
| `grid_rows.jsonl.gz` | Every grid row as the cluster wrote it |
| `rescore_rows.jsonl.gz` | The 46 re-scored curves (3,395 gap-curve rows) |

Not committed: the per-month and per-part grid files and the job logs (they name cluster
users and hosts). All are in `data/cluster/rsw1209.tar.gz` (gitignored; sha256 starts
`f49033ce1e828274`, the same as on the master).

## Which code produced it

The tree `~/mrt-4aa781e/mrt` on the master, patched to `3bab9e3` with
`data/cluster/sw_fix_3bab9e3.patch` (only `experiments/overnight.py` and `sim/methods.py`
differ from `4aa781e` among the run's code; its `COMMIT` file says `3bab9e3`). `3bab9e3`
splits a month into YARN jobs of at most 12 units, each saved on success, and stops the
cutting plane when its region has no interior left (past about 2,500 cuts).

- First launch Dec 10 03:32 saved nothing (every month job killed about 37 min in) and is
  not used.
- Relaunch Dec 10 16:17 with `3bab9e3`: 96 of 96 jobs succeeded, no failed attempts,
  complete Dec 11 08:43 (59,099 s).

The month data (demand, calibrations, paths) are `2d1201`'s.

## Re-scored cutting-plane curves

As in `2d1201`: before `4a70026` a stalled mixture weights LP fell back to the best single
deployed model, delaying some crossings. `experiments.rescore` finds 46 affected exact
cutting-plane curves; all 46 were rerun with `4a70026` on the laptop (macOS) on Dec 11 and
merged with `python3 -m experiments.rescore_merge`. At a target gap of 0.001, 40 crossings
move earlier, from 1,931–3,009 deployments (2 never reached) to 216–314. No crossing moves
later.

## Checks done on the copy

- 720 curves (240 each for retraining, OGD and the cutting plane), no non-finite values,
  5,760 target rows, 288 derandomization rows.
- Merged tables reproduced twice (committed module and the earlier session's merge):
  identical.
