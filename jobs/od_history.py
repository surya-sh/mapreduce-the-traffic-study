"""Every TLC trip since 2019 to Manhattan's zone-to-zone demand by month and hour.

The full-history pass: one MapReduce job over the 1.82 billion trips that
`ingest.history` put on HDFS (`traffic/history/<kind>/<kind>_<month>.tsv.gz`,
2019-01 to 2026-09, taxi and Uber/Lyft). Same input lines and cleaning as
`jobs.od_demand` (repeated here: Hadoop ships this file alone), with the month
and the kind of trip added to the key:

    (origin, destination, month YYYY-MM, weekday or weekend, hour, kind)
        -> trips, distinct dates, total seconds, total miles

so trips over dates is a month's typical demand in that hour and seconds over
trips its mean travel time; before and after congestion pricing (Jan 5, 2025)
falls out by month. The output is millions of rows, so it stays on HDFS: run
it with `--output-dir` and read it with a second, small job or
`hadoop fs -text`, never through `jobs.run`.

    python3 jobs/od_history.py -r hadoop --output-dir hdfs:///user/$USER/traffic/od_history \\
        --jobconf mapreduce.job.reduces=48 hdfs:///user/$USER/traffic/history/
"""

from collections.abc import Iterable, Iterator
from datetime import datetime

from mrjob.job import MRJob

SECONDS = (60, 3 * 3600)
MILES = (0.2, 20.0)
MPH = (1.0, 50.0)

Key = tuple[int, int, str, str, int, str]
Sums = tuple[int, float, float, list[int]]


class ODHistory(MRJob):
    FILES = ["manhattan_zones.tsv"]

    def mapper_init(self) -> None:
        with open("manhattan_zones.tsv") as f:
            self.zones = {line.split("\t", 1)[0] for line in f}

    def mapper(self, _: None, line: str) -> Iterator[tuple[Key, Sums]]:
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 6:
            self.increment_counter("trips", "malformed")
            return
        pickup, seconds, miles, start, end, kind = fields
        if start not in self.zones or end not in self.zones:
            self.increment_counter("trips", "not within Manhattan")
            return
        if start == end:
            self.increment_counter("trips", "within one zone")
            return
        try:
            s, m = float(seconds), float(miles)
            when = datetime.fromisoformat(pickup)
        except ValueError:
            self.increment_counter("trips", "malformed")
            return
        if not (SECONDS[0] <= s <= SECONDS[1] and MILES[0] <= m <= MILES[1]):
            self.increment_counter("trips", "implausible time or distance")
            return
        if not MPH[0] <= m / (s / 3600) <= MPH[1]:
            self.increment_counter("trips", "implausible speed")
            return
        self.increment_counter("trips", "kept")
        days = "weekday" if when.weekday() < 5 else "weekend"
        key = (int(start), int(end), pickup[:7], days, when.hour, kind)
        yield key, (1, s, m, [when.day])

    def combiner(self, key: Key, sums: Iterable[Sums]) -> Iterator[tuple[Key, Sums]]:
        yield key, _add(sums)

    def reducer(
        self, key: Key, sums: Iterable[Sums]
    ) -> Iterator[tuple[Key, tuple[int, int, float, float]]]:
        trips, seconds, miles, days = _add(sums)
        yield key, (trips, len(days), round(seconds, 1), round(miles, 3))


def _add(sums: Iterable[Sums]) -> Sums:
    trips, seconds, miles, days = 0, 0.0, 0.0, set()
    for n, s, m, d in sums:
        trips += n
        seconds += s
        miles += m
        days.update(d)
    return trips, seconds, miles, sorted(days)


if __name__ == "__main__":
    ODHistory.run()
