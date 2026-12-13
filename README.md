# MapReduce the Traffic

## Self-Fulfilling Models: Stable Mixtures at Scale

Big Data (NYU CS-GY 6513, Fall 2026) project. An empirical study of Farina & Perdomo,
*Stabilizing Performative Feedback Loops with Minimal Model Deployments* (arXiv 2609.14065),
on Manhattan traffic, run on Hadoop.

## The idea

A travel-time (ETA) predictor recommends routes. Drivers follow the predictions, which changes
the real travel times, which makes the predictions wrong: the model changes the data it is
judged on (**performative prediction**). A **stable** model stays accurate after everyone
reacts to it. Farina & Perdomo show that a randomized **mixture** of models reaches stability
in about d log(1/ε) deployments for a model with d parameters. Each deployment here is one
MapReduce job over that period's trips, so deployments are also the cost in cluster time.

## Methods compared

- **Deploy once**, never update.
- **Repeated retraining** [PZMH20].
- **OGD / no-regret mixture** [FP26]: for the squared loss, the running mean of what was measured.
- **Cutting-plane mixture**, Algorithm 1 of Farina & Perdomo. The paper's first phase uses the
  volumetric method (Jiang et al. 2020); we use the analytic-center cutting-plane method as a
  stand-in. The second phase (weights by linear program) is the paper's.

## What is verified, tested, and trusted

| | What | Where |
|---|---|---|
| Verified | The deployment job's arithmetic: per route, trip count and mean minutes clamped to the route's box, the same for any split into map, combine and reduce tasks | `core/` (Rust), proved in Lean 4 in the companion repository [mapreduce-the-traffic-proofs](https://github.com/surya-sh/mapreduce-the-traffic-proofs) |
| Tested | The job against an exact reference, the simulator, calibration, methods, MapReduce jobs | `tests/route_job_check.py`, `tests/study/` (pytest) |
| Trusted | Data ingestion, the driver-response model, Hadoop, Python libraries, the Rust compiler | |

Every MapReduce-backed deployment (`jobs/verified.py`) runs `route_job` (`driver/`), a thin
Hadoop Streaming shell around `core/`. `CORE.sha256` is the fingerprint of `core/`; the same
file is in the proofs repository, and `scripts/check.sh` checks it here, so the job the study
runs is the one the proofs are about. In-memory experiments (`Problem.sample`) compute in floats.

Results are conditional on how drivers respond to an ETA, which is modeled (one sensitivity,
swept), not measured.

## Layout

```text
ingest/       download the data, parquet -> trip lines, NYSDOT stations -> route volumes
jobs/         MapReduce jobs (mrjob, Hadoop Streaming): trips, deployments, the experiment grid
sim/          the network, its calibration, the problem in the paper's terms, the methods
experiments/  the study, the 2-hour rehearsal and the cluster run: write results/
results/      small tables everything downstream reads (committed)
core/         the deployment reducer in Rust (no floats, no unsafe)
driver/       route_job: map, combine, reduce and finalize over Hadoop Streaming
notebooks/    the report notebook
viz/          the map demo and the report's figures
report/       the written report (Typst)
tests/        study/ (pytest), route_job_check.py
scripts/      check.sh (every check), cluster-bundle.sh
nix/          Hadoop and Python for the dev shell
```

## Running it

```console
nix develop                  # Rust, Hadoop, Python, DuckDB
./scripts/check.sh           # Rust tests, route_job against its reference, lint, tests
hadoop-up                    # single-node HDFS and YARN; hadoop-down stops them
python3 -m experiments       # every experiment -> results/
python3 -m viz --open        # the map demo (run viz-server in another terminal)
```

Raw data goes to `$TRAFFIC_RAW` (default `~/.local/state/mapreduce-the-traffic/raw`).
`results/` is committed, so the notebook, experiments and demo run without downloading data.
Without Nix: `pip install -r requirements.txt` with Python 3.11+ and a Rust toolchain
(`requirements.txt` is generated from `nix/python.nix` by `nix run .#write-requirements`;
`nix flake check` fails if it is stale).

## Data

| Dataset | Role |
|---|---|
| [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), yellow taxi and high-volume for-hire | Travel times, demand, the trips each MapReduce job reads |
| [NYSDOT Traffic Data Viewer](https://nysdottrafficdata.drakewell.com/publicmultinodemap.asp), annualized station statistics | Volumes per street |
| OpenStreetMap | Manhattan's road network |

## References

1. G. Farina, J. C. Perdomo. *Stabilizing Performative Feedback Loops with Minimal Model Deployments.* 2026. arXiv:2609.14065
2. J. C. Perdomo, T. Zrnic, C. Mendler-Dünner, M. Hardt. *Performative Prediction.* ICML 2020. [PZMH20]
3. G. Farina, J. C. Perdomo. *The Stability of Online Algorithms in Performative Prediction.* 2026. arXiv:2602.24207 [FP26]
4. H. Jiang, Y. T. Lee, Z. Song, S. C. Wong. *An Improved Cutting Plane Method for Convex Optimization, Convex-Concave Games and its Applications.* STOC 2020.
5. J. Dean, S. Ghemawat. *MapReduce: Simplified Data Processing on Large Clusters.* OSDI 2004.

## Authors

Surya Venkatesan (sv3319), Mandaar Pawar (mp7848) and Joe Perinchery (jp8276), NYU Tandon,
CS-GY 6513 Big Data, Fall 2026
