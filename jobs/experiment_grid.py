"""The experiment grid as a MapReduce job: one simulation run per map task.

Input: one JSON spec per line (`python3 -m experiments.grid specs`). Each line
goes to its own map task (`NLineInputFormat`), which runs that unit of the study
(`experiments.grid.run`) and emits its result rows; the reducer only gathers
them. Unlike the other jobs this one needs the project's code, numpy and scipy
on the workers: the repo is shipped as an archive (`--archive`, unpacked as
`repo/`), and the workers use the cluster's own Python, which has numpy and
scipy on Dataproc.

A run can take tens of minutes without writing a line, so the mapper reports
status every 30 s from a thread to keep YARN from killing it as hung.

    python3 jobs/experiment_grid.py -r hadoop --archive repo.tar.gz#repo \\
        --jobconf mapreduce.job.running.map.limit=16 \\
        --output-dir hdfs:///user/$USER/traffic/grid_manhattan specs.jsonl
"""

import json
import os
import sys
import threading
from collections.abc import Iterator

from mrjob.job import MRJob
from mrjob.protocol import RawValueProtocol


class ExperimentGrid(MRJob):
    INPUT_PROTOCOL = RawValueProtocol
    HADOOP_INPUT_FORMAT = "org.apache.hadoop.mapred.lib.NLineInputFormat"
    JOBCONF = {
        "mapreduce.input.lineinputformat.linespermap": 1,
        "mapreduce.task.timeout": 4 * 3600 * 1000,
        "mapreduce.map.memory.mb": 4096,
    }

    def mapper_init(self) -> None:
        # On a worker the shipped repo is ./repo; run locally, the code is importable already.
        if os.path.isdir("repo"):
            sys.path.insert(0, os.path.abspath("repo"))
            os.environ.setdefault("TRAFFIC_RAW", os.path.abspath("repo/data/raw"))
        self._alive = True

        def heartbeat() -> None:
            while self._alive:
                self.set_status("running")
                threading.Event().wait(30)

        threading.Thread(target=heartbeat, daemon=True).start()

    def mapper(self, _: None, line: str) -> Iterator[tuple[str, list[object]]]:
        # NLineInputFormat hands over "offset<TAB>line".
        text = line.split("\t", 1)[-1].strip()
        if not text:
            return
        spec = json.loads(text)
        import experiments as ex
        from experiments import grid

        ex.region = ex.MANHATTAN if spec.get("region") == "manhattan" else ex.MIDTOWN
        for table, row in grid.run(spec):
            yield table, [table, row]
        self.increment_counter("grid", "units done")

    def mapper_final(self) -> None:
        self._alive = False

    def reducer(
        self, table: str, rows: Iterator[list[object]]
    ) -> Iterator[tuple[str, list[object]]]:
        for row in rows:
            yield table, row


if __name__ == "__main__":
    ExperimentGrid.run()
