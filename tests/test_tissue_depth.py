"""metrics/tissue_depth.py: clusters are one feature, a level is located or not per seed, and
depth is read from the fraction of seeds."""

from asterism.metrics.tissue_depth import depth_50, located_fraction, score, tolerance_um

W = 1000.0


def test_tolerance_is_a_tenth_of_the_width_or_half_the_extent():
    assert tolerance_um(W, 1000.0) == 500.0 and tolerance_um(W, 250.0) == 125.0 and tolerance_um(W, 60.0) == 100.0


def test_a_cluster_is_one_feature_and_a_stray_peel_is_false():
    truth, levels, extents = [0.0, 8000.0, -9000.0], [0, 1, 2], [1000.0, 500.0, 250.0]
    # level 0: three peels around it, one inside half its extent; level 1: one peel 300 um off
    # (outside 250); level 2: none; plus one peel 4 w from everything
    peel = [420.0, -900.0, 1300.0, 8300.0, 4000.0]
    s = score(peel, truth, levels, extents, W)
    assert s["located"] == [True, False, False] and s["cluster_size"] == [3, 1, 0]
    assert s["n_false"] == 1 and s["false_x_um"] == [4000.0]
    assert s["ell_consecutive"] == 1 and s["n_located"] == 1
    assert s["nearest_error_um"][0] == 420.0 and s["nearest_error_um"][1] == 300.0


def test_order_of_the_patches_does_not_matter_and_an_empty_peel_locates_nothing():
    a = score([10.0, 7990.0], [8000.0, 0.0], [1, 0], [500.0, 1000.0], W)
    assert a["located"] == [True, True] and a["ell_consecutive"] == 2
    b = score([], [8000.0, 0.0], [1, 0], [500.0, 1000.0], W)
    assert b["located"] == [False, False] and b["n_false"] == 0 and b["cluster_size"] == [0, 0]
    c = score([5.0], [], [], [], W)
    assert c["n_false"] == 1 and c["located"] == []


def test_depth_50_stops_at_the_first_level_under_a_half():
    frac = located_fraction([[True, True, False, True], [True, False, False, True], [True, True, True, False]])
    assert frac == [1.0, 2 / 3, 1 / 3, 2 / 3]
    assert depth_50(frac) == 2 and depth_50([0.4, 1.0]) == 0 and depth_50([]) == 0
