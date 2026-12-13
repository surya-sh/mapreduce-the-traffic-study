# Cluster run `2d1201`

83 months (2019-02 to 2025-12) on the course's Dataproc cluster (3 workers, 50 vCores), run
by `scripts/supervise.sh` around `experiments/overnight.py`. Times are UTC.

## What is here

| File | What |
|---|---|
| `manifest.json` | Settings, input checksums, stage times, bundle commit (`4aa781e`) |
| `gap_curves.csv.gz`, `deployments_to_target.csv`, `derandomize.csv` | The grid's tables, with the re-scored cutting-plane curves merged in (below) |
| `deployments_to_target.before_rescore.csv` | The same table as the cluster wrote it, before the re-score |
| `rescore_rows.jsonl.gz` | The 400 re-scored curves (40,000 gap-curve rows) |
| `mapreduce_runs.csv`, `mapreduce/*.json` | The 24 verified MapReduce runs: 8 months at 17:00, sensitivity 4; retraining 30 deployments, OGD and cutting-plane mixtures 100 |

Not committed: `grid_rows.jsonl` (365 MB, 45 MB gzipped), the per-month grid files and the
per-attempt job logs, which name cluster users and hosts. All are in the full archive,
`data/cluster/r2d1201.tar.gz` (gitignored; sha256 starts `4298c1fc3984e08b`).

## Which code produced it

Bundle `4aa781e` (sha256 starts `43b71443`), unpacked on the master at `~/mrt-4aa781e/`,
`route_job` rebuilt there. One supervisor process ran every stage:

| Stage | When | Seconds |
|---|---|---|
| demand (83/83) | Dec 1, from 21:43 | 4,578 |
| calibrate (83/83) | Dec 2 | 11,467 |
| mapreduce (24/24) | Dec 2 | 31,010 |
| grid (83/83) | Dec 2 – Dec 3, done 02:19 | 55,650 |

The 24 months of `on1128` (2024–2025) reused that run's demand tables, calibrations and path
caches, copied from `~/mrt-b81018b` (`sim/` is unchanged between `b81018b` and `4aa781e`).

## Re-scored cutting-plane curves

Before `4a70026`, a checkpoint whose mixture weights LP stalled fell back to the best single
deployed model, so "stays below target" counted some crossings late. `experiments.rescore`
picks out every exact cutting-plane curve that hands over a single model after a mixture:
590 of the run's curves. They were rerun with `4a70026`:

- 2019-02 to 2023-12, 400 curves: on the laptop (macOS), Dec 11. Merged here.
- 2024-01 to 2025-12, 190 curves: on the cluster, Dec 11 20:34–22:58 (24 YARN jobs, all
  succeeded). **Not merged**: their rows are still on the master, which could not be reached
  when this was committed. Those curves keep the cluster's original rows.

The merge is `python3 -m experiments.rescore_merge <run> <out> data/rescore/2d1201.jsonl`:
each re-scored curve's old rows are replaced and `experiments.grid.combine` rewrites the
tables. Effect at a target gap of 0.001: 15 crossings change. Two are the artifact the fix
is for (2019-05 and 2021-09, 17:00, sensitivity 8: 1,736 → 262 and 218); the other 13 move
by one checkpoint (22 deployments) in either direction, which is the LP solver's
difference between Linux and macOS. The fallback only ever delays a crossing, so a curve
left unmerged can only overstate the cutting plane's cost; the 2024–2025 months of this run
show no outlier of that kind.

## Checks done on the copy

- Grid: 83 of 83 months, 0 missing; 996 exact curves per method.
- All 24 MapReduce runs present.
- Merged tables reproduced twice (by the committed module and by an independent merge of
  the earlier session): identical.
