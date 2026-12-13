"""One deployment's training data as a MapReduce job: trips and mean minutes per route.

Input lines are trip records, `route<TAB>minutes` (see `sim.trips`); the output
is one line per route with how many trips it had and their mean minutes. Every
deployment method learns from exactly this: retraining takes the means as the
next model, and the gradient the mixture methods need is (model - means) / d.
One run of this job is one deployment.

The mapper, combiner and reducer use only the standard library: on Hadoop they
run on the worker nodes, where packages installed for the driver (on Dataproc,
its login node) are not available.

    python3 jobs/route_times.py trips.tsv               # inline
    python3 jobs/route_times.py -r hadoop trips.tsv     # on YARN
"""

from collections.abc import Iterable, Iterator

from mrjob.job import MRJob


class RouteTimes(MRJob):
    def mapper(self, _: None, line: str) -> Iterator[tuple[int, tuple[int, float]]]:
        route, minutes = line.split("\t")
        yield int(route), (1, float(minutes))

    def combiner(
        self, route: int, partials: Iterable[tuple[int, float]]
    ) -> Iterator[tuple[int, tuple[int, float]]]:
        trips, total = 0, 0.0
        for n, minutes in partials:
            trips += n
            total += minutes
        yield route, (trips, total)

    def reducer(
        self, route: int, partials: Iterable[tuple[int, float]]
    ) -> Iterator[tuple[int, tuple[int, float]]]:
        trips, total = 0, 0.0
        for n, minutes in partials:
            trips += n
            total += minutes
        yield route, (trips, total / trips)


if __name__ == "__main__":
    RouteTimes.run()
