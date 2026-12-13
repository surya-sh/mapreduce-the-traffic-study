import os

import numpy as np
import pytest

import jobs
import jobs.verified
from jobs.deployments import Deployments
from jobs.route_times import RouteTimes
from jobs.trip_speeds import TripSpeeds
from tests.study.small import problem


def test_route_times_counts_and_averages_each_route(tmp_path):
    trips = tmp_path / "trips.tsv"
    trips.write_text("0\t4.0\n1\t10.0\n0\t6.0\n2\t7.5\n")
    out = jobs.run(RouteTimes, [str(trips)], "inline")
    assert out.rows == {0: [2, 5.0], 1: [1, 10.0], 2: [1, 7.5]}


def test_a_float_deployment_job_measures_what_the_trips_file_holds(tmp_path):
    p = problem(sensitivity=2.0, noise=0.3)
    deploy = Deployments(
        p, 20_000, tmp_path, "inline", seed=3, keep=True, verified=False
    )
    theta = p.start()
    z = deploy(theta)
    data = np.loadtxt(tmp_path / "deployment_0001.tsv")
    means = np.array([data[data[:, 0] == r, 1].mean() for r in range(p.d)])
    assert np.allclose(z, p.clip(means), atol=1e-6)
    assert np.allclose(z, p.mean(theta), rtol=0.05)
    assert deploy.log[0]["trips"] == 20_000


def _route_job_built() -> None:
    try:
        jobs.verified.binary()
    except FileNotFoundError:
        if os.environ.get("REQUIRE_ROUTE_JOB"):
            raise
        pytest.skip("route_job is not built (cargo build --release in driver/)")


def test_a_verified_deployment_job_is_the_spec_on_the_trips_file(tmp_path):
    _route_job_built()
    p = problem(sensitivity=2.0, noise=0.3)
    deploy = Deployments(p, 20_000, tmp_path, "inline", seed=3, keep=True)
    theta = p.start()
    z = deploy(theta)
    # Spec.V2, in exact integers on the file's thousandths of a minute.
    rows = [
        line.split("\t")
        for line in (tmp_path / "deployment_0001.tsv").read_text().splitlines()
    ]
    milli = {r: [] for r in range(p.d)}
    for route, minutes in rows:
        milli[int(route)].append(round(float(minutes) * 1000))
    for r, (lo, hi) in enumerate(jobs.verified.box_fx(p.lo, p.hi)):
        ms = [min(240_000, max(0, m)) for m in milli[r]]
        want = lo if not ms else min(hi, max(lo, sum(ms) // len(ms)))
        assert round(z[r] * 1000) == want, r
    # And within a thousandth of a minute (plus the box's rounding) of the float job.
    data = np.loadtxt(tmp_path / "deployment_0001.tsv")
    means = np.array([data[data[:, 0] == r, 1].mean() for r in range(p.d)])
    assert np.all(np.abs(z - p.clip(means)) < 1.5e-3)
    assert np.allclose(z, p.mean(theta), rtol=0.05)


def test_a_verified_deployment_gives_free_flow_to_unseen_routes(tmp_path):
    _route_job_built()
    p = problem(sensitivity=2.0, noise=0.3)
    trips = tmp_path / "trips.tsv"
    trips.write_text("0\t5.250\n0\t4.750\n")
    out = jobs.verified.run(trips, p.lo, p.hi, "inline")
    lo, hi = jobs.verified.box_fx(p.lo, p.hi)[0]
    assert out.rows[0] == (2, min(hi, max(lo, 5000)) / 1000)
    for r in range(1, p.d):
        assert out.rows[r] == (0, round(p.lo[r] * 1000) / 1000)


def test_a_verified_deployment_rejects_an_incomplete_reducer_output(tmp_path, monkeypatch):
    # A lost part file must not pass as "those routes had no trips" (free flow).
    _route_job_built()
    p = problem(sensitivity=2.0, noise=0.3)
    trips = tmp_path / "trips.tsv"
    trips.write_text("0\t5.250\n0\t4.750\n1\t3.000\n")
    full = jobs.verified._local(trips)
    assert jobs.verified.run(trips, p.lo, p.hi, "inline").rows[1][0] == 1
    lost = "".join(line + "\n" for line in full.splitlines() if not line.startswith("1\t"))
    monkeypatch.setattr(jobs.verified, "_local", lambda _: lost)
    with pytest.raises(RuntimeError, match="counted 2 trips of 3"):
        jobs.verified.run(trips, p.lo, p.hi, "inline")


def test_trip_speeds_keeps_plausible_midtown_trips_and_classes_them(tmp_path):
    # Zones: 164 Midtown South, 161 Midtown Center (uptown of it), 100 Garment
    # District and 170 Murray Hill (across town from each other), 236 Upper East Side.
    lines = [
        "2026-09-01T08:15:00\t600\t1.0\t164\t161\tyellow",  # uptown, Tuesday 8h
        "2026-09-01T08:45:00\t900\t1.0\t161\t164\tyellow",  # uptown the other way
        "2026-09-05T23:10:00\t480\t0.8\t100\t170\tyellow",  # crosstown, Saturday 23h
        "2026-09-01T08:20:00\t600\t1.0\t164\t236\tyellow",  # leaves Midtown
        "2026-09-01T08:20:00\t600\t1.0\t164\t164\tyellow",  # same zone
        "2026-09-01T08:20:00\t20\t1.0\t164\t161\tyellow",  # 20 seconds
        "2026-09-01T08:20:00\t61\t5.0\t164\t161\tyellow",  # 295 mph
        "not a trip",
    ]
    trips = tmp_path / "trips.tsv"
    trips.write_text("\n".join(lines) + "\n")
    out = jobs.run(TripSpeeds, [str(trips)], "inline")
    assert set(out.rows) == {("uptown", "weekday", 8), ("crosstown", "weekend", 23)}
    uptown = out.rows[("uptown", "weekday", 8)]
    assert uptown["trips"] == 2
    assert np.isclose(uptown["minutes_per_mile"], (600 + 900) / 60 / 2.0)
    assert np.isclose(out.rows[("crosstown", "weekend", 23)]["mph"], 0.8 / (480 / 3600))
    assert out.counters == {
        "kept": 3,
        "not between two Midtown zones": 2,
        "implausible time or distance": 1,
        "implausible speed": 1,
        "malformed": 1,
    }
