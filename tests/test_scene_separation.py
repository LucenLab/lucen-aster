"""Invariant 2: no generated scene contains two primitives closer than 6 w_measured."""

import dataclasses

import numpy as np
import pytest

from asterism import NotBuiltYet
from asterism.constants import MIN_SEPARATION_FACTOR
from asterism.forward.primitives import (Centroid, Scene, SeparationViolation, assert_separation,
                                         generate_scene)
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


@pytest.mark.xfail(raises=NotBuiltYet, strict=True, reason="build step 2: generate_scene")
def test_generated_scenes_never_violate():
    cfg = {"scene": {"kinds": ["centroid", "boundary", "blob"], "n_levels": 8, "gamma": 0.5,
                     "amplitude_model": "ladder", "boundary_sigma_um": 50.0, "blob_width_um": 300.0}}
    for seed in range(50):
        generate_scene(cfg, W, np.random.default_rng(seed))   # Scene.__post_init__ asserts
