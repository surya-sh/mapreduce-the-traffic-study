# Cluster run `on1128`

Every month of 2024–2025 on the course's Dataproc cluster (3 workers, 50 vCores), run by
`experiments/overnight.py`. Times are UTC.

## What is here

| File | What |
|---|---|
| `manifest.json` | Settings, input checksums (demand tables), stage times, bundle commit |
| `gap_curves.csv.gz`, `deployments_to_target.csv`, `derandomize.csv` | The grid's tables (`experiments.grid.combine`) |
| `grid_rows.jsonl.gz` | Every grid row: 24 months × 7,326 rows = 175,824 |
| `mapreduce_runs.csv`, `mapreduce/*.json` | The 12 verified MapReduce runs: months 2024-06, 2024-12, 2025-02, 2025-06 at 17:00, sensitivity 4; retraining 30 deployments, OGD and cutting-plane mixtures 100, every deployment a `route_job` Hadoop Streaming job |

Not committed: the per-month grid files (the same rows as `grid_rows.jsonl.gz`) and the
per-attempt job logs, which name cluster users and hosts. Both are in the full archive,
`data/cluster/on1128_results.tar.gz` (gitignored; sha256 starts `2d5e0e66701b7e01`).

## Which code produced it

The cluster ran bundle `b81018b` (the manifest's `commit`), patched file by file:

| Stage | When | Code |
|---|---|---|
| demand (24/24) | Nov 28, 22:33–23:49 | `b81018b` + `3c8907d`, `aac3490`, `23e59fa` |
| calibrate (24/24) | Nov 28, 23:49–00:42 | same |
| mapreduce (12/12) | Nov 29, 15:38–21:01 | `jobs/verified.py`, `experiments/overnight.py` as of `3ec0925` |
| mapreduce, 2024-06 retraining replaced | Nov 30, after 01:23 | `eaa8009` + rerun on an idle cluster (see below) |
| grid (24/24, every month on its first attempt) | Nov 29, 21:09–23:57 | `experiments/overnight.py`, `jobs/verified.py`, `jobs/yarn.py` as of `eaa8009` |

The patches change how stages are scheduled, retried and saved, not what a grid unit or a
deployment computes (`experiments/grid.py`, `sim/`, `core/`, `driver/` are as in `b81018b`).
Earlier attempts of the grid (Nov 28 and the first Nov 29 attempt) saved nothing and none of
their output is used.

Note: `settings.mapreduce_parallel` in the manifest says 6 because the grid stage, run last,
rewrote the settings with its default. The MapReduce stage ran with 4 at once.

## Checks done on the copy

- `grid_rows.jsonl` equals the 24 month files joined, 7,326 rows each.
- All 12 MapReduce runs present; each run's gap within a few percent of the same method on
  in-memory samples.

## One run replaced: 2024-06 retraining

The first cluster run gave a gap of 2.82712 (2.38 ETA RMS, 125.7 s per job), outside every
in-memory seed for that month (1.86–2.15). It ran on Nov 29 while the master was killing
`hadoop` clients, and the retry path of `3ec0925` could read a deployment's output before all
its part files were in; `route_job finalize` gives the missing routes free flow, so the read
passed silently. Fixed in `eaa8009` (wait for YARN before reading) and guarded since
`eefadca` (every deployment must count every trip in its input).

Rerun of the same deterministic run on an idle cluster with `eaa8009`: gap **1.91476**
(1.957 ETA RMS, 55.1 s per job), against 1.94480 in memory. It replaces the first run in
`mapreduce/2024-06_retrain.json` and `mapreduce_runs.csv`; the first run's record is above.
