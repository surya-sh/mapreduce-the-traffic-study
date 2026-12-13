"""Real trips to hourly Midtown speeds: the job that calibrates the simulator.

Input lines are TLC trips as `ingest.prepare` writes them:

    pickup time (ISO)<TAB>seconds<TAB>miles<TAB>pickup zone<TAB>dropoff zone<TAB>kind

The mapper keeps trips between two different Midtown zones (`midtown_zones.tsv`,
shipped with the job), drops implausible ones, and calls each uptown (it runs
along the avenues, either way) or crosstown from where the two zones sit on the
grid. The reducer gives, for every (group, weekday or weekend, hour):

    trips, minutes per mile (total time over total distance), mph, and the
    spread of single trips' log pace

The pace per hour, against the fastest hour, is how congested Midtown is; the
spread is the simulator's trip noise. Counters report what cleaning removed.

The mapper, combiner and reducer use only the standard library (see
`jobs.route_times` for why).

    python3 jobs/trip_speeds.py trips/*.tsv                   # inline
    python3 jobs/trip_speeds.py -r hadoop hdfs:///user/me/trips
"""

import math
from collections.abc import Iterable, Iterator
from datetime import datetime

from mrjob.job import MRJob

# A trip is kept if all of these hold; taxi meters and apps log some nonsense.
SECONDS = (60, 3600)
MILES = (0.3, 6.0)
MPH = (1.0, 45.0)

Key = tuple[str, str, int]
Sums = tuple[int, float, float, float, float]


class TripSpeeds(MRJob):
    FILES = ["midtown_zones.tsv"]

    def mapper_init(self) -> None:
        self.zones: dict[str, tuple[float, float]] = {}
        with open("midtown_zones.tsv") as f:
            for line in f:
                zone, along, east, _ = line.rstrip("\n").split("\t")
                self.zones[zone] = (float(along), float(east))

    def mapper(self, _: None, line: str) -> Iterator[tuple[Key, Sums]]:
        fields = line.split("\t")
        if len(fields) != 6:
            self.increment_counter("trips", "malformed")
            return
        pickup, seconds, miles, start, end, _ = fields
        a, b = self.zones.get(start), self.zones.get(end)
        if a is None or b is None or start == end:
            self.increment_counter("trips", "not between two Midtown zones")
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
        group = "uptown" if abs(a[0] - b[0]) >= abs(a[1] - b[1]) else "crosstown"
        days = "weekday" if when.weekday() < 5 else "weekend"
        log_pace = math.log(s / 60 / m)
        yield (group, days, when.hour), (1, s, m, log_pace, log_pace * log_pace)

    def combiner(self, key: Key, sums: Iterable[Sums]) -> Iterator[tuple[Key, Sums]]:
        yield key, _add(sums)

    def reducer(
        self, key: Key, sums: Iterable[Sums]
    ) -> Iterator[tuple[Key, dict[str, float]]]:
        trips, seconds, miles, logs, squares = _add(sums)
        mean = logs / trips
        yield (
            key,
            {
                "trips": trips,
                "minutes_per_mile": seconds / 60 / miles,
                "mph": miles / (seconds / 3600),
                "log_pace_sd": math.sqrt(max(squares / trips - mean * mean, 0.0)),
            },
        )


def _add(sums: Iterable[Sums]) -> Sums:
    trips, seconds, miles, logs, squares = 0, 0.0, 0.0, 0.0, 0.0
    for n, s, m, lp, lp2 in sums:
        trips += n
        seconds += s
        miles += m
        logs += lp
        squares += lp2
    return trips, seconds, miles, logs, squares


if __name__ == "__main__":
    TripSpeeds.run()
