// Final report for CS-GY 6513 (Big Data), Fall 2026, in the course's required structure
// (Final_Project_Report_Expectation.pdf): title page, contents, then sections 1-8.
// Figures: python3 -m viz.report_figures   (report/figures/manhattan/*.png from run on1128)
// Build:   typst compile report.typ

#set document(
  title: "MapReduce the Traffic: Final Report",
  author: ("Surya Venkatesan", "Mandaar Pawar", "Joe Perinchery"),
)
#set page(paper: "us-letter", margin: (x: 1in, y: 1in), numbering: "1")
#set text(font: "New Computer Modern", size: 11pt)
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.4em, below: 0.8em, text(size: 13pt, it))
#show heading.where(level: 2): it => block(above: 1.1em, below: 0.6em, text(size: 11.5pt, it))
#show link: set text(fill: rgb("#1a4d8f"))
#show table: set par(justify: false)
#show table: set text(size: 9.5pt)
#show figure.caption: set text(size: 9.5pt)

// Things to fill in before submitting show in red, so none can slip through.
#let todo(body) = text(fill: rgb("#c0392b"), weight: "bold")[[TO DO: #body]]
#let repo = link("https://github.com/surya-sh/mapreduce-the-traffic-study")[`github.com/surya-sh/mapreduce-the-traffic-study`]
#let readme = link("https://github.com/surya-sh/mapreduce-the-traffic-study#running-it")["Running it" section]
#let proofs-repo = link("https://github.com/surya-sh/mapreduce-the-traffic-proofs")[`github.com/surya-sh/mapreduce-the-traffic-proofs`]
#let never = text(fill: luma(120))[never]
#let run = raw("on1128")

// ---------- Title page ----------
#page(numbering: none)[
  #v(1.0in)
  #align(center)[
    #line(length: 100%, stroke: 1.5pt)
    #v(0.5em)
    #text(size: 22pt, weight: "bold")[MapReduce the Traffic]
    #v(0.2em)
    #text(size: 14pt)[Stable Travel-Time Prediction for Manhattan at Scale, \ with a Formally Verified Core]
    #v(0.5em)
    #line(length: 100%, stroke: 1.5pt)

    #v(0.4in)
    #text(size: 13pt, weight: "bold")[Final Project Report]

    #v(0.5in)
    #grid(
      columns: (1fr, 1fr, 1fr),
      gutter: 1em,
      ..(
        ("Surya Venkatesan", "sv3319"),
        ("Mandaar Pawar", "mp7848"),
        ("Joe Perinchery", "jp8276"),
      ).map(((name, id)) => [
        #text(weight: "bold")[#name] \
        Net ID: #raw(id)
      ]),
    )

    #v(0.6in)
    #table(
      columns: (auto, auto),
      stroke: none,
      align: (right, left),
      inset: (x: 8pt, y: 5pt),
      [*Course*], [CS-GY 6513 Big Data (Section E), Prof. Amit Patel],
      [*Semester*], [Fall 2026],
      [*School*], [NYU Tandon School of Engineering],
      [*Code*], [#repo],
    )
  ]
]

// ---------- Contents ----------
#page(numbering: none)[
  #outline(title: "Table of Contents", indent: auto, depth: 2)
]
#counter(page).update(1)

// ---------- 1 ----------
= Executive summary

*Project.* MapReduce the Traffic: stable travel-time prediction for Manhattan at scale.

*Summary.* A navigation app predicts how long each road will take. Drivers follow the
predictions, the roads it recommends fill up, and the predictions become wrong: the model
changes the traffic it is judged on. This is _performative prediction_ @pzmh20. A model is
_stable_ if it stays the best predictor of the traffic it causes. Farina & Perdomo
@fp26stab prove that a randomized _mixture_ of models can always be made stable in about
$d log(1 slash epsilon)$ deployments for a model with $d$ parameters, but report no
experiments. We test their claim on all of Manhattan.

Trip records from the NYC Taxi and Limousine Commission (yellow taxis and Uber/Lyft), state
traffic counts and the OpenStreetMap road network calibrate a traffic simulator of
Manhattan, one month at a time. On it, an ETA model with one predicted pace for each of
$d = 181$ road corridors is deployed four ways. *Every deployment is one MapReduce job* over
that period's trips, so a method's deployment count is its cost in cluster time. The
arithmetic inside that job is written in Rust and proved correct in the Lean 4 theorem
prover. On the course's Dataproc cluster we ran 24 months of experiments and 12 complete
learning runs in which every deployment was a verified Hadoop job, then repeated the study
over seven years (83 months, 2019--2025, 24 more verified runs) and pushed the feedback four
times further in a separate sweep.

*Findings* (all conditional on a modeled driver response, swept over two sensitivities):

- Feedback is weak at night ($rho$ from 0.004 to 0.25 at 3:00) and strong at the rush hours
  ($rho$ from 1.1 to 5.1 at 8:00 and 17:00), where repeated retraining has no guarantee.
- Retraining fails only when drivers react strongly at the peaks: it settles at a gap of 1 to
  3 and stays there. Otherwise it is the cheapest method by far (4 to 6 deployments).
- The online-gradient (OGD) mixture always converges, but needs 64 to 1,076 deployments for a
  gap of 0.001 as feedback grows.
- The cutting-plane mixture needs a nearly constant 218 to 306 deployments in every setting:
  its cost is set by the model's size $d$, not by the feedback strength, as the paper predicts.
- Over seven years and up to eight times the feedback ($rho$ up to 14), the cutting plane
  still needs 174 to 314 deployments, while OGD's median grows to 3,622 and some settings
  do not reach the target within 4,000 (@sec:wide).
- The 36 verified MapReduce runs on the cluster agree with the in-memory runs within about
  10%, most within a few percent; the one exception is a run whose gap is near zero both
  ways (0.005 against 0.011).

*Objectives.*
+ Measure how many deployments each method needs to reach a stable model on a realistic,
  data-calibrated traffic network, and how that depends on feedback strength.
+ Run the study at scale on Hadoop, with each deployment a MapReduce job over real trips.
+ Make the numbers every method learns from trustworthy: prove the deployment job's
  arithmetic correct, for any way Hadoop splits the work.

*Technologies.* HDFS, Hadoop MapReduce and YARN (mrjob and Hadoop Streaming) on NYU's Google
Cloud Dataproc cluster and on a single-node Hadoop for development; Python (PyArrow, pandas,
NumPy, SciPy, HiGHS, NetworkX) for ingestion, the simulator and the methods; Rust for the
verified deployment reducer; Lean 4 and Aeneas for its proofs; Nix for reproducible tool
versions; Matplotlib, MapLibre GL and Typst for figures, the map demo and this report.

// ---------- 2 ----------
= Code execution instructions

The code is at #repo. Its README (#readme) describes the layout and the high-level logic;
the proofs are in a companion repository (#proofs-repo). In short:

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    inset: 6pt,
    stroke: 0.5pt + luma(160),
    table.header([*Folder*], [*Role*]),
    [`ingest/`], [Download TLC trip records (Parquet) and write one text line per trip, gzipped, into HDFS; NYSDOT count stations; the OpenStreetMap road network of Manhattan.],
    [`jobs/`], [MapReduce jobs (mrjob and Hadoop Streaming): hourly origin-destination demand, trip speeds, one deployment (`verified.py`), and the experiment grid.],
    [`sim/`], [The road network and its corridors, the calibration of one month, the simulator, and the methods.],
    [`experiments/`], [The study: the local rehearsal and the cluster driver (`overnight.py`), which writes `results/`.],
    [`core/`, `driver/`], [The deployment reducer in Rust, proved in Lean, and `route_job`, its Hadoop Streaming wrapper.],
    [`viz/`, `report/`], [The map demo, the figures, and this report.],
  ),
  caption: [Repository layout.],
)

*Running it.* Everything runs inside the Nix development shell, which pins every tool
version (Python, Rust, Hadoop, DuckDB). Without Nix, `pip install -r requirements.txt` with
Python 3.11+ and a Rust toolchain also works.

```console
nix develop                  # pinned Python, Rust, Hadoop, DuckDB
./scripts/check.sh           # every check: Rust, route_job, lint, pytest
hadoop-up                    # single-node HDFS and YARN (hadoop-down stops them)
python3 -m experiments       # every experiment -> results/
python3 -m viz --open        # the interactive map demo
python3 -m viz.report_figures  # this report's figures from results/overnight/on1128
```

The small result tables in `results/` are committed, so the figures, the notebook and the
demo run without downloading any data. To rebuild from raw data, `python3 -m ingest.history`
loads every month of trips into HDFS, and on a cluster

```console
python3 -m experiments.overnight all --run-id <id>   # all four stages
python3 -m experiments.overnight status --run-id <id>
```

runs the four stages. Every stage saves each finished piece and skips it when rerun, so a
stage that dies part way is resumed by running it again.

*High-level logic.* (1) `ingest.history` puts each month's trips into HDFS. (2) The
`od_demand` MapReduce job turns a month of trips into hourly trips and mean travel times
between every pair of taxi zones. (3) `sim.manhattan.calibrate` fits the month's network to
those travel times. (4) A method proposes a model (a pace per corridor); the simulator
makes drivers respond to it and samples 100,000 trips; the verified `route_job` MapReduce
job turns those trips into a measured pace per corridor; the method updates and proposes
the next model. (5) The experiment grid runs every (month, hour, sensitivity, method, seed)
combination, one map task each, on YARN.

// ---------- 3 ----------
= Technological challenges

Most of the difficulty was not in the algorithms but in running long jobs reliably on a
shared cluster. @tab:challenges lists what went wrong and what fixed it; each fix is a
commit in the repository.

#figure(
  table(
    columns: (1.6fr, 1.6fr),
    align: (left, left),
    inset: 6pt,
    stroke: 0.5pt + luma(160),
    table.header([*Problem*], [*Fix*]),
    [*Processes killed on the shared master.* Something on the class's master node SIGKILLs long-running processes, mostly `hadoop jar` clients a few minutes in. Jobs on the workers were never affected.],
    [The driver no longer depends on its client staying alive: it reads the YARN application id, waits for YARN to report the job's state, and judges the output only then. It never resubmits over a live job.],
    [*One big job lost everything.* A single 2,160-unit grid job was killed by YARN after 37 minutes, with nothing saved.],
    [One YARN job per month, then per chunk of at most 12 units, each saved as soon as it succeeds. Every stage skips saved work, so rerunning it resumes it. A supervisor script reruns stages until all is saved.],
    [*A worker pool hung for 14 hours* when its processes were killed and it lost tasks.],
    [Each (month, method) MapReduce run is its own subprocess, saved on success.],
    [*A silently corrupted result.* One run read a reducer's output before all of its files were in; routes with no data fell back to free flow, and the gap came out 2.83 instead of 1.91.],
    [A deployment must count every trip it was given, or it fails and is retried. The run was redone, and the provenance file records the replacement.],
    [*Cluster workers lack scientific Python.* Grid tasks import SciPy; the workers' Python does not have it.],
    [Grid tasks run with the master's conda Python; mappers and reducers of the data jobs use only the standard library, or the static Rust binary.],
    [*Numerical breakdown under extreme feedback.* Past about 2,500 cuts the cutting plane's region has no interior left, its center becomes NaN and the linear program fails.],
    [The method stops there. Runs that never reach that point give byte-identical results.],
    [*A stalled linear program.* With many cuts, or with noisy gradients, the program that picks the mixture's weights can be so degenerate that the solver runs out its time limit without an answer; the fallback, the best single model, scored far worse.],
    [The mixture of the previous checkpoint is now a candidate too. In run #run this touched only sampled-response curves and exact ones past 1,120 deployments, so none of its numbers change. In the later runs it had delayed 42 crossings (up to 3,009 deployments instead of about 265); those curves were rerun with the fix and merged in (@sec:wide).],
    [*Hadoop and Lean tooling.* Hadoop's Streaming jar sits at a different path on Dataproc; Lean's checker crashes on some module layouts.],
    [Locate the jar the way mrjob does; check proof modules one by one.],
  ),
  caption: [Problems met on the way and how they were solved.],
) <tab:challenges>

*Lessons from these.* On a shared cluster, assume any process can die at any time: save
small units of work, make every step safe to rerun, and check what came back (here, that a
deployment saw every trip it was sent) instead of trusting that a job "succeeded". The
corrupted run would have gone unnoticed without a check comparing it against the in-memory
result.

// ---------- 4 ----------
= Changes in technology

#figure(
  table(
    columns: (1fr, 1fr, 1.8fr),
    align: (left, left, left),
    inset: 6pt,
    stroke: 0.5pt + luma(160),
    table.header([*Proposal*], [*What we used*], [*Why, and the effect*]),
    [PySpark], [Hadoop MapReduce (mrjob, Hadoop Streaming)], [Every aggregation we need is a single map-and-reduce pass; Spark's in-memory iteration brings nothing when each deployment must be its own pass over new data. Using MapReduce also makes "one deployment = one job" literal, so a method's deployment count is its cluster cost.],
    [NYC Open Data traffic datasets], [TLC trip records, NYSDOT counts, OpenStreetMap], [A pending request for traffic data pointed us to these. They give travel times on every trip, which open traffic-speed feeds did not, and a road network for all of Manhattan.],
    [Midtown, 61 routes], [All of Manhattan, 181 corridors on 13,578 road links], [A real network with real paths instead of a grid of avenues and streets. The model grew from 61 to 181 parameters, so each method needs more deployments, and the cluster became necessary.],
    [Tests only], [Rust core proved in Lean 4 (via Aeneas)], [Every number a method learns from goes through one reducer; proving it correct for any split into map, combine and reduce tasks removes Hadoop's partitioning as a source of error.],
    [Local runs], [Dataproc cluster, plus a Nix-pinned single-node Hadoop], [The same commands run on the laptop and on the cluster; the cluster reproduced the laptop's results (@sec:repro).],
  ),
  caption: [Technology changes against the original proposal.],
)

// ---------- 5 ----------
= Uncovered aspects from the presentation

== The study in the paper's terms

A model $theta in Theta subset RR^d$ is one predicted pace (minutes per km) per corridor,
$d = 181$, and $Theta$ is the box from free flow to eight times free flow. Deploying
$theta$ yields data $z$: the mean pace per corridor measured from that period's trips. The
loss is $ell(z, theta) = norm(theta - z)^2 slash (2d)$. The _stability gap_ of a mixture is
its expected loss on the traffic its own models cause minus that of the best single model on
the same traffic; a gap $g$ is about $sqrt(2g)$ minutes of excess ETA error. The four
methods:

- *Deploy once.* The model fit to pre-deployment traffic, never updated.
- *Repeated retraining* @pzmh20. Each deployment is the model fit to the previous period.
- *OGD mixture* @fp26ogd. Online gradient descent, which for this loss is the running mean
  of all observations; the output is the uniform mixture of every deployed model.
- *Cutting-plane mixture* @fp26stab, Algorithm 1. Phase I deploys the center of the set of
  models not yet ruled out and cuts it with each deployment's gradient; Phase II solves a
  linear program for mixture weights. The paper uses the volumetric method @jlsw20 in
  Phase I; *we use the analytic-center cutting-plane method as a stand-in*, with the same
  query pattern but no worst-case guarantee.

How drivers respond to a predicted time cannot be learned from historical data: nobody
deployed these models. Drivers between two zones split over their routes by a logit on the
routes' _predicted_ times, with one _sensitivity_ parameter that we sweep (1 and 4). Every
result is conditional on this response model.

== Feedback strength follows the clock

#figure(
  image("figures/manhattan/rho.png", width: 82%),
  caption: [Feedback strength $rho$ for each of the 24 months of 2024--2025, weekday hours. Run #run.],
) <fig:rho>

Congestion makes travel times steeply sensitive to volume, so $rho$ tracks the clock
(@fig:rho). At 3:00 it is at most 0.25, where retraining is guaranteed to converge; at both
rush hours it is above 1 in every month and both sensitivities.

== Gaps over deployments, and negative gaps

#figure(
  image("figures/manhattan/gap_curves.png", width: 100%),
  caption: [Stability gap of each method's output after $k$ deployments, median over the 24 months, exact response. The vertical axis is linear near zero and logarithmic beyond. Run #run.],
) <fig:gaps>

@fig:gaps shows the full curves behind the headline numbers. Retraining is fastest when it
works and flat when it fails; OGD falls steadily at about $1 slash k$; the cutting plane
makes slow progress while it narrows down the model and then drops sharply. At 17:00 with
sensitivity 4 its gap goes _below zero_ (down to $-0.022$ in some months). This is not an
error: a randomized mixture can beat every single model on the traffic it causes, and a gap
$<= 0$ means stable. The stricter EVI gap of the paper is never negative and is at most about
$10^(-8)$ on those rows: the mixtures are certified stable.

== Derandomizing

The paper guarantees that the mixture's _mean_ (one model instead of a lottery) is also
stable only for $rho <= 1$. For OGD the mean was more stable than the mixture at every $rho$
we tested (up to 9.6). For the cutting plane the mean is as good while $rho$ is moderate, but
at $rho$ between 4 and 10 it loses 0.001 to 0.01, because those mixtures rely on their
randomization. That the mean held beyond $rho = 1$ is a finding on this network, not a rule.

== The cluster reproduces the laptop <sec:repro>

Before the cluster run we rehearsed the full pipeline on the laptop's single-node Hadoop for
two months (December 2024 and February 2025: 47.7 million trips read, 15.8 million kept, 180
grid units and 860 verified jobs in 48 minutes). For the 14,616 gap values the two runs
share, 89% are bit-identical and $rho$ is identical everywhere. The only real differences
are in the cutting plane, at most 0.0067, where the HiGHS linear-program solver takes
slightly different paths on Linux and macOS.

== What exactly is verified

The deployment job computes, per corridor, the number of trips and their mean pace, clamped
to the corridor's box, or free flow where no trip used it. It is written in Rust with no
floating point and no `unsafe` code, translated to Lean by Aeneas @aeneas, and proved in
Lean 4 @lean against a separate specification: the result is the same for any split of the
trips into map, combine and reduce tasks and any arrival order; it never overflows or panics
on valid input; and the estimate is within $1 slash 1000$ of a minute of the exact mean.
Eight automated gates (specification checksums, re-extraction, proofs, an axiom audit of 42
theorems, no `sorry`, differential tests) must pass on a commit before its results are used.
Not verified: the simulator, the methods and the LP solver (tested instead), and the data
ingestion and Hadoop itself (trusted, and listed in the repository).

// ---------- 6 ----------
= Lessons learned

*What worked well.*
- _Making the cost visible._ Treating each deployment as a MapReduce job turned an
  abstract count in a theorem into hours of cluster time, which is what makes the
  difference between a few hundred and a thousand deployments matter.
- _Rehearsing first._ The two-month local rehearsal used the same code and commands as the
  cluster run, so the cluster run's failures were all operational, never logical, and its
  results could be checked against the rehearsal's bit for bit.
- _Small, saved units of work._ After the fixes in @tab:challenges, 24 months of the grid
  ran on their first attempt.
- _Recording provenance._ Every result folder names the commit, inputs (by checksum) and
  stage times that produced it, so a corrupted run could be traced and replaced.

*What was hard.* Debugging on a shared cluster where processes die without a visible cause;
keeping the claims honest (a stable model is not necessarily an accurate one, and a stable
traffic pattern is not necessarily an uncongested one); and keeping the verified core and the
study in step as the study's needs changed.

*How we overcame it.* By designing for failure (resume, verify, then trust), by checking
every cluster result against an independent in-memory run, and by writing down what is
verified, what is tested and what is trusted, so that no number claims more than it has.

// ---------- 7 ----------
= Future improvements

- *Measure the driver response.* The largest assumption is how drivers react to an ETA.
  Congestion pricing in Manhattan (from January 2025) is a natural experiment that could
  calibrate it from data.
- *The COVID months on their own.* The 83-month run includes 2020--2021, when light traffic
  lowered $rho$; a closer look at how the methods behave across that break is left open.
  So is merging the cluster's re-scored cutting-plane curves for 2024--2025 into that run
  (@sec:wide), which can only lower its counts.
- *The paper's own Phase I.* Implement the volumetric cutting-plane method @jlsw20 instead of
  the analytic-center stand-in.
- *Stopping without an oracle.* Our deployment counts use the simulator's exact gap; in
  practice the cutting plane would stop on its own certificate.
- *Extend the proofs* to the input validators and to OGD's running-mean update, and add a
  checker that verifies a run's reported gap from its logged weights in exact arithmetic.
- *A static Linux build* of `route_job`, so the cluster runs exactly the audited binary.

// ---------- 8 ----------
= Data sources and results

== Data sources

#figure(
  table(
    columns: (1.6fr, 2.2fr),
    align: (left, left),
    inset: 6pt,
    stroke: 0.5pt + luma(160),
    table.header([*Source*], [*What we use*]),
    [NYC TLC trip records @tlc: yellow taxi and high-volume for-hire (Uber, Lyft), 2019--2026],
    [Pickup and dropoff zone and time of every trip: travel times and demand. About 1.8 billion trips in HDFS; every month of 2024--2025 used in run #run.],
    [NYSDOT Traffic Data Viewer @nysdot, annualized station statistics],
    [Daily volumes and peak-hour shares at count stations, for road capacities.],
    [OpenStreetMap @osm],
    [Manhattan's road network: 13,578 directed links, grouped into 181 corridors.],
  ),
  caption: [Data sources. Code: #repo.],
)

*Processing at scale.* Each month is tens of millions of trips. For the 24 months of run
#run the cluster built each month's demand table from the taxi and Uber/Lyft trips in
HDFS (53 minutes in all), calibrated each month (53 minutes), ran the 12 verified
learning runs (5.4 hours, 920 Hadoop jobs) and the experiment grid (2.8 hours, 175,824
result rows), on three workers with 50 vCores. The 83-month run `2d1201` took 28.5 hours
of cluster time: demand 1.3 hours, calibration 3.2, 24 verified learning runs 8.6 (1,840
Hadoop jobs) and a grid of 13,446 units and 1.2 million rows in 15.5. On the full trip set, the trip-cleaning job
reads 73 million trips of one quarter in under 3 minutes.

== Results

#figure(
  image("figures/manhattan/deployments.png", width: 90%),
  caption: [Deployments needed to reach a stability gap of 0.001 (about 2.7 seconds of ETA error per corridor), exact response. Bars are medians over the 24 months, lines the range. Run #run.],
) <fig:deploy>

@fig:deploy is the main result. When drivers react mildly, retraining reaches the target in 4
to 6 deployments, even though $rho > 1$: $rho > 1$ removes the guarantee, not necessarily
the convergence. When they react strongly at the peaks, retraining #never reaches it. OGD
always gets there, but its cost rises steeply with feedback, to a median of 1,076
deployments at 17:00. The cutting-plane mixture needs 240 to 306 in every peak setting
(218 at night): its cost is set by the model's size, as the theory's $d log(1 slash epsilon)$
says. So the paper's advantage is real where it claims to be, under strong feedback, but
"few deployments" means a few hundred for a 181-parameter model, and where feedback is weak,
plain retraining is far cheaper.

== Seven years, and stronger feedback <sec:wide>

Two later cluster runs test whether the result holds beyond 2024--2025. Run `2d1201` repeats
the study for 83 months (February 2019 to December 2025) at four sensitivities (1, 2, 4, 8),
up to 1,800 deployments per curve. The sweep `sw1209` takes the 24 months of 2024--2025 to
sensitivities 8 to 32, up to 4,000 deployments, exact response only.

#figure(
  image("figures/manhattan/cost_vs_rho.png", width: 100%),
  caption: [Deployments to a gap of 0.001 against feedback strength, one point per month, peak hour and sensitivity: runs `2d1201` (664 settings) and `sw1209` (240). Hollow circles did not reach the target within the run's limit (1,800 or 4,000). Retraining is not shown: from sensitivity 4 it reaches the target in no month outside the COVID spring of 2020.],
) <fig:cost-rho>

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, left, right, right),
    inset: 5pt,
    stroke: 0.5pt + luma(160),
    table.header([*Run*], [*17:00, sens.*], [*Retraining*], [*OGD*], [*Cutting plane*]),
    [`2d1201`], [1], [6], [108], [306],
    [`2d1201`], [4], [#never], [966], [262],
    [`2d1201`], [8], [#never], [1,406], [240],
    [`sw1209`], [16], [#never], [2,617], [265],
    [`sw1209`], [32], [#never], [3,622], [265],
  ),
  caption: [Median deployments to a gap of 0.001 at 17:00 (83 months for `2d1201`, 24 for `sw1209`). At sensitivity 32, 9 of the 24 OGD settings do not reach it within 4,000.],
) <tab:wide>

@fig:cost-rho and @tab:wide give the clearest form of the paper's claim we have: as $rho$
grows from 1 to 14, OGD's cost grows from tens to thousands of deployments, while the
cutting plane stays between 174 and 314 in all 904 peak settings. The 24 verified runs of
`2d1201` (8 months from 2019 to 2023, 17:00, sensitivity 4) agree with the in-memory runs
within about 10%, except retraining in April 2020, where both gaps are near zero (0.005
against 0.011). COVID months stand out through $rho$: in spring 2020 light traffic brought
$rho$ near 1, and retraining converged even at sensitivity 4.

Both runs were hit by the stalled linear program of @tab:challenges, which delayed 42
cutting-plane crossings (two in `2d1201` read 1,736 instead of 262 and 218). Those curves
were rerun with the fix and merged; for 2024--2025 of `2d1201` the cluster's rerun could not
be retrieved in time, and those curves, none of which is an outlier, keep their original,
conservative counts. Each run's `PROVENANCE.md` records the details.

#figure(
  image("figures/manhattan/mapreduce.png", width: 90%),
  caption: [Stability gap at the end of the 12 verified MapReduce runs (17:00, sensitivity 4; 30 deployments for retraining, 100 for the mixtures), every deployment a verified Hadoop job over 100,000 trips on the cluster (filled), against the same method in memory (open). Run #run.],
) <fig:mr>

@fig:mr checks the whole pipeline at scale: in every month and for every method, the
learning run whose deployments were real Hadoop jobs through the verified reducer lands
within a few percent of the same method in memory. A verified job took 55 to 80 seconds on
the cluster, almost all of it YARN start-up, so 300 deployments cost several hours: the
deployment count is the cost.

#figure(
  image("figures/manhattan/demo_2024-12_light.png", width: 100%),
  caption: [The interactive map demo, December 2024 at 17:00, after 330 deployments. Each panel is one method; roads are colored by how far the model's predicted pace is from the pace drivers then get. Retraining (second panel) is still off by 14.5 minutes per trip; the two mixtures are within about half a minute.],
) <fig:demo>

The map demo (@fig:demo) animates the four methods side by side on the real network and can
switch between ETA error and congestion, which makes the point that matters most for
interpretation: _stable is not uncongested_, and _stable is not automatically accurate_.

#bibliography("refs.yml", title: "References", style: "ieee")
