"""Invariant 2: no generated scene contains two primitives closer than 6 w_measured."""

import dataclasses

import numpy as np
import pytest

from asterism.constants import MIN_SEPARATION_FACTOR
from asterism.forward.primitives import (Centroid, Scene, SeparationViolation, WProfile,
                                         assert_separation, generate_scene)
from asterism.units import Q_

W = Q_(654.0, "um")


def test_factor_is_six_and_comes_from_constants():
    assert MIN_SEPARATION_FACTOR == 6


def test_separation_at_exactly_6w_passes():
    assert_separation(Q_([0.0, 6 * 654.0, 12 * 654.0], "um"), W)


def test_separation_below_6w_raises():
    with pytest.raises(SeparationViolation):
        assert_separation(Q_([0.0, 5.9 * 654.0], "um"), W)


def test_scene_constructor_enforces_the_invariant():
    close = (Centroid(Q_(0.0, "um"), 1.0, 0), Centroid(Q_(2 * 654.0, "um"), 0.5, 1))
    with pytest.raises(SeparationViolation):
        Scene(primitives=close, w_measured=W, gamma=0.5)


def test_separation_is_not_a_scene_parameter():
    """The factor is not something a config can turn down."""
    assert "min_separation" not in {f.name for f in dataclasses.fields(Scene)}


PROFILE = WProfile(Q_([-30, -20, -10, 0, 10, 20, 30], "mm"),
                   Q_([2020, 1477, 1180, 1084, 1180, 1477, 2020], "um"))
CFG = {"scene": {"kinds": ["centroid", "boundary", "blob"], "n_levels": 6, "roi_mm": 60, "margin_w": 2,
                 "gamma": 0.5, "amplitude_model": "ladder", "boundary_sigma_um": 50.0,
                 "blob_width_um": 300.0, "boundary_dc": 0.0}}


def test_generated_scenes_never_violate():
    """50 seeds under the local-w rule (E1's off-axis profile) and 20 under constant w."""
    for seed in range(50):
        s = generate_scene(CFG, W, np.random.default_rng(seed), w_profile=PROFILE)   # __post_init__ asserts
        assert s.min_gap_local_w() >= 6.0 and len(s.primitives) == 6
        assert sorted(s.levels()) == list(range(6))
    for seed in range(20):
        assert generate_scene(CFG, W, np.random.default_rng(seed)).min_gap_local_w() >= 6.0


def test_generation_is_seed_reproducible_and_seed_sensitive():
    a = generate_scene(CFG, W, np.random.default_rng(3), w_profile=PROFILE)
    b = generate_scene(CFG, W, np.random.default_rng(3), w_profile=PROFILE)
    c = generate_scene(CFG, W, np.random.default_rng(4), w_profile=PROFILE)
    assert a == b and a != c


def test_empty_scene_and_roi_too_small():
    assert generate_scene({"scene": {**CFG["scene"], "n_levels": 0}}, W, np.random.default_rng(0)).primitives == ()
    with pytest.raises(ValueError, match="cannot hold"):
        generate_scene({"scene": {**CFG["scene"], "n_levels": 8}}, W, np.random.default_rng(0), w_profile=PROFILE)


def test_physical_amplitude_model_makes_gamma_an_output():
    s = generate_scene({"scene": {**CFG["scene"], "amplitude_model": "physical", "kinds": ["centroid"]}},
                       W, np.random.default_rng(0), w_profile=PROFILE)
    assert s.gamma is None
    assert s.implied_gamma == pytest.approx(2 ** -1.5, rel=1e-6)      # incoherent: sqrt(N) ~ L**1.5


def test_e8_fence():
    """separation_w is ignored without the flag; with it the Scene records the violation."""
    ok = generate_scene({"scene": {**CFG["scene"], "separation_w": 2}}, W, np.random.default_rng(0), w_profile=PROFILE)
    assert ok.separation_factor == 6 and not ok.violation_allowed
    e8 = generate_scene({"scene": {**CFG["scene"], "separation_w": 2, "allow_violation": True}},
                        W, np.random.default_rng(0), w_profile=PROFILE)
    assert e8.violation_allowed and e8.separation_factor == 2 and e8.min_gap_local_w() < 6.0
    with pytest.raises(ValueError, match="violation_allowed"):
        Scene((Centroid(Q_(0.0, "um"), 1.0, 0), Centroid(Q_(3000.0, "um"), 1.0, 1)), W, 0.5, separation_factor=2)
