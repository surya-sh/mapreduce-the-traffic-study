import numpy as np
import pytest

from sim.methods import cutting_plane, deploy_once, retrain
from tests.study.small import problem
from viz.demo import ETA_ERROR, WARMUP, run_frames
from viz.maplibre import CONGESTION, RunFrames, write_page

ROUTES = [(f"route {r}", (f"Street {r}",), int(r >= 3)) for r in range(7)]


def test_demo_frames_carry_eta_error_and_congestion_for_every_frame():
    p = problem(sensitivity=4.0)
    rng = np.random.default_rng(0)
    for trace in (
        deploy_once(p, p.mean),
        retrain(p, p.mean, 12),
        cutting_plane(p, p.mean, 8),
    ):
        frames = run_frames(p, trace, learn=8, hold=4, rng=rng)
        assert set(frames.levels) == {ETA_ERROR.name, CONGESTION.name}
        for levels in frames.levels.values():
            assert levels.shape == (WARMUP + 8 + 4, p.d)
            assert levels.min() >= 0 and levels.max() <= 1
        assert len(frames.captions) == WARMUP + 12
        # Before any model there is no ETA to be wrong.
        assert not frames.levels[ETA_ERROR.name][:WARMUP].any()


def test_a_model_that_is_right_about_its_traffic_shows_no_eta_error():
    p = problem(sensitivity=4.0)
    trace = deploy_once(p, p.mean)
    trace.models[0] = p.stable_point()
    frames = run_frames(p, trace, learn=2, hold=1, rng=np.random.default_rng(0))
    assert frames.levels[ETA_ERROR.name].max() < 1e-6
    assert frames.levels[CONGESTION.name][WARMUP:].min() > 0


def test_page_holds_every_view_and_rejects_missing_levels(tmp_path):
    levels = {
        ETA_ERROR.name: np.zeros((2, 7)),
        CONGESTION.name: np.full((2, 7), 0.5),
    }
    run = RunFrames("A run", levels, ["first", "second"])
    out = tmp_path / "page.html"
    write_page(
        out, ROUTES, ["one", "two"], [run], "Title", views=(ETA_ERROR, CONGESTION)
    )
    html = out.read_text()
    assert '"name":"ETA error"' in html and '"name":"Congestion"' in html
    assert "feature-state" in html

    wrong = RunFrames("A run", {ETA_ERROR.name: np.zeros((3, 7))}, ["first", "second"])
    with pytest.raises(ValueError, match="ETA error levels"):
        write_page(out, ROUTES, ["one", "two"], [wrong], "Title", views=(ETA_ERROR,))
