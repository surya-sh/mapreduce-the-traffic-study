"""Real trips to Manhattan's hourly zone-to-zone demand and travel times.

Input lines are TLC trips as `ingest.prepare` writes them (taxi and Uber/Lyft
alike):

    pickup time (ISO)<TAB>seconds<TAB>miles<TAB>pickup zone<TAB>dropoff zone<TAB>kind

The mapper keeps trips between two different Manhattan zones
(`manhattan_zones.tsv`, shipped with the job), drops implausible ones, and the
reducer gives, for every (origin, destination, weekday or weekend, hour):

    trips, the number of distinct days they fell on, total seconds and miles

so trips per day is that hour's demand between the two zones and seconds over
trips its mean travel time. Counters report what cleaning removed. Standard
library only, as for every job here.

    python3 jobs/od_demand.py trips/*.tsv
    python3 jobs/od_demand.py -r hadoop hdfs:///user/me/trips
"""

from collections.abc import Iterable, Iterator
from datetime import datetime

from mrjob.job import MRJob
from mrjob.step import MRStep

SECONDS = (60, 3 * 3600)
MILES = (0.2, 20.0)
MPH = (1.0, 50.0)

Key = tuple[int, int, str, int]
Sums = tuple[int, float, float, list[str]]


class ODDemand(MRJob):
    FILES = ["manhattan_zones.tsv"]

    def steps(self) -> list[MRStep]:
        return [
            MRStep(
                mapper_init=self.mapper_init,
                mapper=self.mapper,
                combiner=self.combiner,
                reducer=self.reducer,
            )
        ]

    def mapper_init(self) -> None:
        with open("manhattan_zones.tsv") as f:
            self.zones = {line.split("\t", 1)[0] for line in f}

    def mapper(self, _: None, line: str) -> Iterator[tuple[Key, Sums]]:
        fields = line.split("\t")
        if len(fields) != 6:
            self.increment_counter("trips", "malformed")
            return
        pickup, seconds, miles, start, end, _ = fields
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
        key = (int(start), int(end), days, when.hour)
        yield key, (1, s, m, [when.date().isoformat()])

    def combiner(self, key: Key, sums: Iterable[Sums]) -> Iterator[tuple[Key, Sums]]:
        yield key, _add(sums)

    def reducer(
        self, key: Key, sums: Iterable[Sums]
    ) -> Iterator[tuple[Key, tuple[int, int, float, float]]]:
        trips, seconds, miles, dates = _add(sums)
        yield key, (trips, len(dates), seconds, miles)


def _add(sums: Iterable[Sums]) -> Sums:
    trips, seconds, miles, dates = 0, 0.0, 0.0, set()
    for n, s, m, d in sums:
        trips += n
        seconds += s
        miles += m
        dates.update(d)
    return trips, seconds, miles, sorted(dates)


if __name__ == "__main__":
    ODDemand.run()
