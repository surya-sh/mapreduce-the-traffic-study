"""The Manhattan simulator on a hand-made network small enough to check by hand.

Two zone pairs. Pair 0 has two routes: one on a fast avenue, one on a side
street. Pair 1 has a single route sharing the avenue, so the pairs interact.
"""

import numpy as np
import pytest
import scipy.sparse as sp

import jobs
from jobs.od_demand import ODDemand
from sim.manhattan import Links, ManhattanNetwork, _access, _corridor_key, _shortest
from sim.methods import cutting_plane, retrain
from sim.problem import Problem

# Links: 0 avenue A->B, 1 avenue B->C, 2 side street A->C, 3 avenue C->D.
KM = np.array([1.0, 1.0, 2.5, 1.0])


def links() -> Links:
    return Links(
        tail=np.array([0, 1, 0, 2]),
        head=np.array([1, 2, 2, 3]),
        km=KM,
        free_min=np.array([1.5, 1.5, 5.0, 1.5]),
        capacity=np.array([1200.0, 1200.0, 800.0, 1200.0]),
        corridor=np.array([0, 0, 1, 0]),  # the avenue is corridor 0, the side street 1
        corridors=["Avenue", "Side street"],
        nodes=[10, 11, 12, 13],
        lines=[
            [[0, 0], [0, 1]],
            [[0, 1], [0, 2]],
            [[0, 0], [0.5, 2]],
            [[0, 2], [0, 3]],
        ],
        names=["Avenue", "Avenue", "Side", "Avenue"],
    )


def network(
    sensitivity: float = 4.0, demand: tuple[float, float] = (1500.0, 600.0)
) -> ManhattanNetwork:
    road = links()
    # Paths: 0 = avenue A->C, 1 = side street A->C (pair 0); 2 = avenue B->D (pair 1).
    rows = [0, 0, 1, 2, 2]
    cols = [0, 1, 2, 1, 3]
    paths = sp.csr_matrix((np.ones(5), (rows, cols)), shape=(3, 4))
    corr_km = sp.csr_matrix((road.km, (np.arange(4), road.corridor)), shape=(4, 2))
    return ManhattanNetwork(
        road,
        paths,
        (paths @ corr_km).tocsr(),
        np.array([0, 0, 1]),
        np.array(demand),
        [(1, 2), (2, 3)],
        np.array([4.0, 3.0]),
        sensitivity,
    )


def test_shares_sum_to_one_per_pair_and_favor_the_predicted_faster_path():
    net = network()
    shares = net.respond(np.array([1.0, 3.0]))  # avenue predicted much faster
    assert np.isclose(shares[0] + shares[1], 1) and np.isclose(shares[2], 1)
    assert shares[0] > shares[1]
    flipped = net.respond(np.array([5.0, 1.0]))
    assert flipped[1] > flipped[0]


def test_corridor_pace_is_vehicle_minutes_over_vehicle_km():
    net = network()
    shares = np.array([0.7, 0.3, 1.0])
    flow = net.link_flows(shares)
    assert np.allclose(flow, [1050, 1050 + 600, 450, 600])
    t = net.link_times(shares)
    pace = net.times(shares)
    avenue = [0, 1, 3]
    assert np.isclose(pace[0], (flow[avenue] @ t[avenue]) / (flow[avenue] @ KM[avenue]))
    assert np.isclose(pace[1], t[2] / KM[2])


def test_an_empty_network_runs_at_free_flow():
    net = network(demand=(0.0, 0.0))
    shares = net.habit()
    assert np.allclose(net.times(shares), net.free_flow)
    assert np.allclose(net.link_congestion(shares), 0)


def test_the_methods_run_on_it_unchanged():
    p = Problem.of(network(sensitivity=8.0), 0.0)
    theta = p.stable_point()
    assert np.allclose(p.mean(theta), theta, atol=1e-7)
    trace = cutting_plane(p, p.mean, 60)
    assert p.gap(*trace.output()) < 1e-3
    assert retrain(p, p.mean, 5).deployments == 5


def test_corridors_split_major_roads_by_direction_and_band():
    total = {"Broadway": 9000.0, "Short St": 300.0}
    up = {"name": "Broadway", "highway": "primary"}
    # 5th Avenue at 14th Street, a little uptown along the avenue, then back.
    a, b = [-73.9937, 40.7358], [-73.9900, 40.7420]
    assert _corridor_key(up, [a, b], total).startswith("Broadway, uptown")
    assert _corridor_key(up, [b, a], total).startswith("Broadway, downtown")
    small = {"name": "Short St", "highway": "residential"}
    assert _corridor_key(small, [a, b], total).startswith("Local streets, uptown")
    near = _corridor_key(up, [a, b], total, band_km=1.0)
    assert near != _corridor_key(up, [a, b], total, band_km=50.0)


def test_access_points_spread_over_a_zone():
    pos = {
        n: [0.0, float(n)] for n in range(30)
    }  # a zone that is a line north to south
    access = _access(list(range(30)), pos, k=3)
    assert len(set(access)) == 3
    assert min(access) < 10 and max(access) > 20
    assert _access([4], {4: [0, 0]}, k=3) == [4, 4, 4]


def test_shortest_path_takes_the_faster_route():
    road = links()
    out = [[0, 2], [1], [3], []]
    assert _shortest(out, road, road.free_min, 0, 2) == [0, 1]
    slow_avenue = road.free_min.copy()
    slow_avenue[0] = 10
    assert _shortest(out, road, slow_avenue, 0, 2) == [2]
    assert _shortest(out, road, road.free_min, 3, 0) is None


def test_od_demand_counts_trips_days_and_cleans(tmp_path):
    lines = [
        "2026-09-01T17:05:00\t600\t2.0\t161\t236\tyellow",  # Midtown Center -> UES South
        "2026-09-02T17:40:00\t900\t2.0\t161\t236\tfhvhv",  # same pair and hour, next day
        "2026-09-05T09:00:00\t300\t1.0\t236\t161\tyellow",  # Saturday, the other way
        "2026-09-01T17:05:00\t600\t2.0\t161\t161\tyellow",  # within one zone
        "2026-09-01T17:05:00\t600\t2.0\t161\t132\tyellow",  # to JFK
        "2026-09-01T17:05:00\t10\t2.0\t161\t236\tyellow",  # ten seconds
        "garbage",
    ]
    trips = tmp_path / "trips.tsv"
    trips.write_text("\n".join(lines) + "\n")
    out = jobs.run(ODDemand, [str(trips)], "inline")
    assert out.rows[(161, 236, "weekday", 17)] == [2, 2, 1500.0, pytest.approx(4.0)]
    assert out.rows[(236, 161, "weekend", 9)] == [1, 1, 300.0, pytest.approx(1.0)]
    assert len(out.rows) == 2
    assert out.counters == {
        "kept": 3,
        "within one zone": 1,
        "not within Manhattan": 1,
        "implausible time or distance": 1,
        "malformed": 1,
    }


def test_a_month_has_its_own_demand_table_and_calibration(tmp_path, monkeypatch):
    import json

    from sim import manhattan

    monkeypatch.setattr(manhattan, "MONTHS", tmp_path)
    assert manhattan.demand_path() == manhattan.DEMAND
    assert manhattan.calibration_path() == manhattan.CALIBRATION
    assert manhattan.demand_path("2025-02") == tmp_path / "od_demand_2025-02.csv.gz"
    assert (
        manhattan.calibration_path("2025-02") == tmp_path / "calibration_2025-02.json"
    )

    (tmp_path / "calibration_2025-02.json").write_text(
        json.dumps({"days": "weekday", "free_mult": 1.25, "expansion": 7.0})
    )
    seen = {}

    def build(hour, days, sensitivity, expansion, free_mult, band_km, major_km, month):
        seen.update(hour=hour, free_mult=free_mult, month=month)
        return network(sensitivity)

    monkeypatch.setattr(manhattan, "build", build)
    net = manhattan.calibrated(8, 2.0, month="2025-02")
    assert seen == {"hour": 8, "free_mult": 1.25, "month": "2025-02"}
    assert np.allclose(net.demand, network().demand * 7.0)
