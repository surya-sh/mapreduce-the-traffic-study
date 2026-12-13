from experiments.rescore import affected


def test_a_curve_is_affected_when_one_model_follows_a_mixture(tmp_path):
    head = "month,hour,sensitivity,rho,trips,method,seed,k,gap,support\n"
    rows = [
        "2024-01,8,8,1,0,cutting_plane,exact,1,1,1",  # a lone model before any mixture
        "2024-01,8,8,1,0,cutting_plane,exact,50,0,7",
        "2024-01,8,8,1,0,cutting_plane,exact,99,0,7",
        "2024-01,17,8,1,0,cutting_plane,exact,1,1,1",
        "2024-01,17,8,1,0,cutting_plane,exact,50,0,7",
        "2024-01,17,8,1,0,cutting_plane,exact,99,0.2,1",  # the fallback
        "2024-01,17,8,1,0,ogd,exact,99,0.2,1",
        "2024-01,17,16,1,100000,cutting_plane,0,50,0,7",
        "2024-01,17,16,1,100000,cutting_plane,0,99,0.2,1",  # sampled: not rerun
    ]
    path = tmp_path / "gap_curves.csv"
    path.write_text(head + "\n".join(rows) + "\n")
    assert affected(path) == [("2024-01", 17, 8.0)]
