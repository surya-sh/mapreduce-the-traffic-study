"""The MapReduce jobs and how the rest of the code runs them.

- `jobs.trip_speeds`: real TLC trips -> hourly Midtown speeds (calibration).
- `jobs.route_times`: one deployment's trips -> trips and mean minutes per route
  (what every deployment method learns from).

`run` uses mrjob's inline runner, which needs no Hadoop, unless the
`MRJOB_RUNNER` environment variable or its `runner` argument names another:
`hadoop` runs on the shell's single-node Hadoop (hadoop.nix) or on Dataproc,
whichever `hadoop` is on PATH.
"""

import importlib.util
import inspect
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mrjob.job import MRJob


# Counter groups Hadoop itself reports; `run` keeps only the job's own.
_HADOOP_COUNTERS = {
    "File Input Format Counters",
    "File Output Format Counters",
    "File System Counters",
    "Job Counters",
    "Map-Reduce Framework",
    "Shuffle Errors",
}


def default_runner() -> str:
    return os.environ.get("MRJOB_RUNNER", "inline")


@dataclass(frozen=True)
class Output:
    rows: dict[Any, Any]  # the job's output, key -> value
    counters: dict[str, int]  # what its own tasks counted, summed over steps
    seconds: float  # wall time, including the runner's own overhead
    runner: str


def run(job: type[MRJob], inputs: Iterable[str], runner: str | None = None) -> Output:
    """Run `job` over the `inputs` paths (local, or hdfs:// on a cluster)."""
    runner = runner or default_runner()
    if runner != "inline":
        job = _staged(job)
    instance = job(args=["-r", runner, *inputs])
    start = time.perf_counter()
    with instance.make_runner() as r:
        r.run()
        rows = {_hashable(k): v for k, v in instance.parse_output(r.cat_output())}
        counters: dict[str, int] = {}
        for step in r.counters():
            for group, counts in step.items():
                if group.strip() in _HADOOP_COUNTERS:
                    continue
                for name, count in counts.items():
                    counters[name] = counters.get(name, 0) + count
    return Output(rows, counters, time.perf_counter() - start, runner)


def _hashable(key: Any) -> Any:
    """JSON turns a tuple key into a list; turn it back."""
    return tuple(key) if isinstance(key, list) else key


def _staged(job: type[MRJob]) -> type[MRJob]:
    """`job`, loaded from a copy of this directory whose path has no spaces.

    mrjob's Hadoop runner uploads the job's script and files with
    `hadoop fs -put`, which cannot read a local path with a space in it (a
    checkout in iCloud Drive has several). Elsewhere this returns `job` itself.
    """
    script = Path(inspect.getsourcefile(job) or "")
    if " " not in str(script):
        return job
    copy = Path(tempfile.mkdtemp(prefix="jobs-")) / script.parent.name
    shutil.copytree(script.parent, copy, ignore=shutil.ignore_patterns("__pycache__"))
    name = f"staged_{script.stem}"
    spec = importlib.util.spec_from_file_location(name, copy / script.name)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # mrjob finds the script through the class's module
    spec.loader.exec_module(module)
    return getattr(module, job.__name__)
