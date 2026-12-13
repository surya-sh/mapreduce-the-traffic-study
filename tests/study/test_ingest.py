import math

import pytest

from ingest.volumes import _label
from sim import calibrate
from sim.midtown import ALONG_KM, grid, in_midtown, routes


def test_grid_runs_uptown_along_fifth_avenue():
    along, east = grid(40.7644, -73.9730)  # 5th Avenue at 59th Street
    assert math.isclose(along, ALONG_KM, abs_tol=0.15) and abs(east) < 0.15
    assert in_midtown(40.7536, -73.9808)  # 5th Avenue at 42nd Street
    assert not in_midtown(40.7831, -73.9712)  # the Upper West Side


def test_nysdot_route_names_map_to_route_labels():
    assert _label("W 34TH ST") == "34th St" and _label("E 23RD ST") == "23rd St"
    assert _label("E 73 ST") == "73rd St"
    assert _label("AV OF THE AMRCS") == "6th Ave"
    assert _label("PARK AVE SOUTH") == "Park Ave"
    assert _label("FDR DRIVE") is None


@pytest.mark.skipif(not calibrate.available(), reason="needs the tables in results/")
def test_calibrated_network_reproduces_the_measured_speeds():
    # With drivers split as counted, every route's time over free flow is the
    # measured pace over the free-flow pace, at any hour.
    for hour in (3, 8, 17):
        city = calibrate.midtown(hour)
        pace = calibrate.paces()["pace"]
        ratio = city.net.times(city.net.habit()) / city.net.free_flow
        for g in (0, 1):
            measured = max(pace[g, hour] / pace[g].min(), 1 + 0.15 * 0.1**4)
            assert ratio[city.net.group == g] == pytest.approx(measured)
    assert len(city.routes) == len(routes())
