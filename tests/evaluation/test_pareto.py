from nlos.evaluation.pareto import family, pareto_front


def test_front_keeps_only_points_not_beaten_on_both_axes():
    points = [(0.01, 0.80), (0.02, 0.79), (0.03, 0.85), (0.5, 0.84), (1.0, 0.86)]
    assert pareto_front(points) == [(0.01, 0.80), (0.03, 0.85), (1.0, 0.86)]


def test_pruning_rows_share_one_family():
    assert family("structured pruning (keep 25%), PTQ int8") == "structured pruning, PTQ int8"
    assert family("reference, PTQ int8") == "reference"
