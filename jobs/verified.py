"""One deployment's job through the verified reducer (`driver/src/bin/route_job.rs`).

The same job as `jobs.route_times`, except that every number a method learns from comes out of
the Rust in `core/`, proved in Lean against the specification `Spec.V2` (in the verification
repository; see the README): per route, the trip count and the mean minutes clamped to the
route's box, free flow where the route had no trips.

- The trips file is the one `sim.trips.write` makes: `route<TAB>minutes`, minutes with three
  decimals, which `route_job map` reads exactly in thousandths of a minute.
- The box `[lo, hi]` per route is rounded to thousandths of a minute here; that rounding, and
  the trips file's, are the only steps outside the proofs.
- Trips longer than `TIME_BOUND` minutes are clipped to it before averaging (`Spec.V2.studyConfig`).

Runners:

- `inline` / `local`: `route_job map | sort | route_job reduce`, in subprocesses.
- `hadoop`: a Hadoop Streaming job (`-mapper`, `-combiner`, `-reducer` are `route_job`), on the
  shell's single-node Hadoop or a cluster, whichever `hadoop` is on PATH. On a cluster the
  workers and the driver run the binary `ROUTE_JOB_BIN` points to; on Dataproc both are Linux,
  so one static Linux build serves both (not yet set up).

Both end with `route_job finalize` on the driver, which turns each route's merged partial into
its estimate, so routes with no trips get free flow from the same verified code.
"""

import glob
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from jobs import Output, default_runner, yarn

ROOT = Path(__file__).resolve().parent.parent
SCALE = 1000  # thousandths of a minute: the trips file's three decimals, exactly
TIME_BOUND = 240  # minutes; Spec.V2.studyConfig
MAX_TRIPS = 1_000_000_000  # per route per deployment; Spec.V2.studyConfig
ATTEMPTS = 3  # per Hadoop job; see _hadoop
RETRY_SECONDS = 30
CONFIG = [
    "--scale",
    str(SCALE),
    "--time-bound",
    str(TIME_BOUND),
    "--max-trips",
    str(MAX_TRIPS),
]


def binary() -> Path:
    """The `route_job` binary: `ROUTE_JOB_BIN`, else the release build in `driver/`."""
    path = Path(
        os.environ.get("ROUTE_JOB_BIN", ROOT / "driver/target/release/route_job")
    )
    if not path.exists():
        raise FileNotFoundError(
            f"{path}: build it with `cargo build --release` in driver/"
        )
    return path


def box_fx(lo: np.ndarray, hi: np.ndarray) -> list[tuple[int, int]]:
    """Each route's box in thousandths of a minute (rounded), checked like `Spec.V2.RouteBox`."""
    out = []
    for a, b in zip(lo, hi, strict=True):
        lo_fx, hi_fx = round(float(a) * SCALE), round(float(b) * SCALE)
        if not 0 <= lo_fx <= hi_fx <= TIME_BOUND * SCALE:
            raise ValueError(f"box [{a}, {b}] minutes is outside [0, {TIME_BOUND}]")
        out.append((lo_fx, hi_fx))
    return out


def _run(args: list[str], stdin: str | None = None, **kw: object) -> str:
    p = subprocess.run(args, input=stdin, capture_output=True, text=True, **kw)  # type: ignore[call-overload]
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, args[:3]))} failed: {p.stderr.strip()}")
    return p.stdout


def _sorted(text: str) -> str:
    """Lines sorted by route, as Hadoop's shuffle delivers them to a reducer."""
    lines = text.splitlines(keepends=True)
    return "".join(sorted(lines, key=lambda line: line.split("\t", 1)[0]))


def _local(trips: Path) -> str:
    """Map, shuffle and reduce in subprocesses; returns the reducer's output."""
    exe = str(binary())
    mapped = _run([exe, "map", *CONFIG], trips.read_text())
    return _run([exe, "reduce", *CONFIG], _sorted(mapped))


def _streaming_jar() -> str:
    if "HADOOP_STREAMING_JAR" in os.environ:
        return os.environ["HADOOP_STREAMING_JAR"]
    hadoop = shutil.which("hadoop")
    if hadoop is None:
        raise FileNotFoundError("hadoop is not on PATH")
    home = Path(os.path.realpath(hadoop)).parent.parent
    for pattern in (
        str(
            Path(hadoop).parent.parent / "share/hadoop/tools/lib/hadoop-streaming-*.jar"
        ),
        str(home / "share/hadoop/tools/lib/hadoop-streaming-*.jar"),
        "/usr/lib/hadoop/hadoop-streaming*.jar",  # Dataproc (where mrjob finds it)
        "/usr/lib/hadoop-mapreduce/hadoop-streaming*.jar",
    ):
        jars = sorted(glob.glob(pattern))
        if jars:
            return jars[-1]
    raise FileNotFoundError("no hadoop-streaming jar; set HADOOP_STREAMING_JAR")


def _hadoop(trips: Path) -> str:
    """A Hadoop Streaming job over the trips file; returns the reducers' output."""
    # Hadoop's `-files` and `fs -put` cannot take local paths with spaces; stage both.
    stage = Path(tempfile.mkdtemp(prefix="route-job-"))
    exe = stage / "route_job"
    shutil.copy2(binary(), exe)
    local = stage / "trips.tsv"
    shutil.copy2(trips, local)
    run = f"traffic/deployments/{uuid.uuid4().hex}"
    cmd = "./route_job {} " + " ".join(CONFIG)
    try:
        # On a shared master a `hadoop` client can be killed (exit 9) while its job is fine
        # or before it starts. The job is deterministic, so try again from a clean output.
        for attempt in range(1, ATTEMPTS + 1):
            try:
                _run(["hadoop", "fs", "-mkdir", "-p", run])
                _run(["hadoop", "fs", "-put", "-f", str(local), f"{run}/trips.tsv"])
                _run(["hadoop", "fs", "-rm", "-r", "-f", "-skipTrash", f"{run}/out"])
                try:
                    _run(
                        [
                            "hadoop", "jar", _streaming_jar(),
                            "-files", str(exe),
                            "-mapper", cmd.format("map"),
                            "-combiner", cmd.format("combine"),
                            "-reducer", cmd.format("reduce"),
                            "-input", f"{run}/trips.tsv",
                            "-output", f"{run}/out",
                        ]
                    )  # fmt: skip
                except RuntimeError as e:
                    # A killed client leaves its job running: wait for it before deciding.
                    yarn.wait_all(str(e), poll=10)
                    test = ["hadoop", "fs", "-test", "-e", f"{run}/out/_SUCCESS"]
                    if subprocess.run(test).returncode != 0:
                        raise
                return _run(["hadoop", "fs", "-cat", f"{run}/out/part-*"])
            except RuntimeError:
                if attempt == ATTEMPTS:
                    raise
                time.sleep(RETRY_SECONDS)
        raise AssertionError("unreachable")
    finally:
        subprocess.run(
            ["hadoop", "fs", "-rm", "-r", "-f", "-skipTrash", run], capture_output=True
        )
        shutil.rmtree(stage, ignore_errors=True)


def run(
    trips: Path, lo: np.ndarray, hi: np.ndarray, runner: str | None = None
) -> Output:
    """One deployment: the trips file -> per route `(trips, estimate in minutes)`, every route."""
    runner = runner or default_runner()
    boxes = box_fx(lo, hi)
    start = time.perf_counter()
    reduced = _hadoop(trips) if runner == "hadoop" else _local(trips)
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as f:
        f.writelines(f"{r}\t{a}\t{b}\n" for r, (a, b) in enumerate(boxes))
    try:
        final = _run(
            [str(binary()), "finalize", *CONFIG, "--box", f.name], _sorted(reduced)
        )
    finally:
        os.unlink(f.name)
    rows: dict[int, tuple[int, float]] = {}
    for line in final.splitlines():
        route, count, estimate = line.split("\t")
        rows[int(route)] = (int(count), int(estimate) / SCALE)
    if sorted(rows) != list(range(len(boxes))):
        raise RuntimeError("route_job finalize did not return every route")
    # Every trip must be counted once. An incomplete reducer output (a part file missing
    # from a read) would otherwise pass: finalize gives the missing routes free flow.
    counted, sent = sum(c for c, _ in rows.values()), _lines(trips)
    if counted != sent:
        raise RuntimeError(
            f"route_job counted {counted} trips of {sent} in {trips.name}: incomplete output"
        )
    return Output(rows, {}, time.perf_counter() - start, runner)


def _lines(path: Path) -> int:
    """Non-empty lines in a trips file (what `route_job map` reads, one trip each)."""
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())
