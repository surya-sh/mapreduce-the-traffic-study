"""What the cluster run's supervisor asks: which of a stage's work is not saved yet."""

from experiments import overnight, rehearsal
from sim import manhattan


def test_missing_counts_only_months_whose_previous_stage_is_saved(
    tmp_path, monkeypatch
):
    have = {"demand": {"2019-01", "2019-02"}, "calibration": {"2019-01"}}
    monkeypatch.setattr(
        manhattan, "demand_path",
        lambda m: tmp_path / ("d" if m in have["demand"] else "none") / m,
    )  # fmt: skip
    monkeypatch.setattr(
        manhattan, "calibration_path",
        lambda m: tmp_path / ("c" if m in have["calibration"] else "none") / m,
    )  # fmt: skip
    for d in ("d", "c"):
        (tmp_path / d).mkdir()
    for m in have["demand"]:
        (tmp_path / "d" / m).touch()
    for m in have["calibration"]:
        (tmp_path / "c" / m).touch()
    ms = overnight.months("2019-01", "2019-03")
    run = tmp_path / "run"
    assert overnight.missing("demand", ms, [], run) == ["2019-03"]
    assert overnight.missing("calibrate", ms, [], run) == ["2019-02"]
    assert overnight.missing("grid", ms, [], run) == ["2019-01"]
    (run / "grid").mkdir(parents=True)
    (run / "grid" / "2019-01.jsonl").touch()
    assert overnight.missing("grid", ms, [], run) == []
    assert overnight.missing("mapreduce", ms, ["2019-01"], run) == [
        f"2019-01_{n}" for n in rehearsal.MAPREDUCE
    ]


def test_a_split_month_saves_each_part_and_resumes_where_it_stopped(
    tmp_path, monkeypatch
):
    units = [{"u": i} for i in range(10)]
    assert overnight.parts(units, 0) == [units]
    assert overnight.parts(units, 12) == [units]
    assert [len(p) for p in overnight.parts(units, 4)] == [4, 4, 2]
    assert sum(overnight.parts(units, 4), []) == units

    monkeypatch.setattr(rehearsal, "specs", lambda *a: units)
    monkeypatch.setattr(
        overnight, "_archive", lambda stage, ms, hours: stage / "repo.tar.gz"
    )
    ran, fail = [], {"at": 1}

    def job(name, part, stage, archive, limit, out, attempts):
        ran.append(name)
        if len(ran) - 1 == fail["at"]:
            return None, attempts
        return [f'{{"u": {u["u"]}}}' for u in part], 1

    monkeypatch.setattr(overnight, "_grid_job", job)
    run = tmp_path / "run"
    line = overnight._grid_month("2024-01", [8], [8.0], 0, 4, run, None, chunk=4)
    assert "FAILED" in line and not (run / "grid" / "2024-01.jsonl").exists()
    assert ran == ["2024-01.p00of03", "2024-01.p01of03"]
    fail["at"] = -1
    ran.clear()
    overnight._grid_month("2024-01", [8], [8.0], 0, 4, run, None, chunk=4)
    assert ran == ["2024-01.p01of03", "2024-01.p02of03"]  # part 0 was saved
    rows = (run / "grid" / "2024-01.jsonl").read_text().splitlines()
    assert rows == [f'{{"u": {i}}}' for i in range(10)]


def test_slow_curves_split_into_interleaved_parts_and_nothing_else_does():
    units = rehearsal.specs(["2024-01"], [17], [32.0], (), rehearsal.DERANDOMIZE)
    out = overnight.split_slow(units, 4)
    assert overnight.split_slow(units, 1) == units
    slow = [u for u in units if u["exp"] == "targets" and u["method"] != "retrain"]
    assert len(out) == len(units) + 3 * len(slow)
    for u in slow:
        assert [
            o["part"] for o in out if {**o, "part": None} == {**u, "part": None}
        ] == [[i, 4] for i in range(4)]
    assert all(
        "part" not in o for o in out if o not in slow and o.get("method") == "retrain"
    )
