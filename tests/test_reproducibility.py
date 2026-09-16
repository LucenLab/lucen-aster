"""Invariant 9: identical config plus seed reproduces bitwise-identical output."""

import numpy as np
import pytest

from asterism import NotBuiltYet
from asterism.forward.noise import sample
from asterism.forward.skull import sample_screen
from asterism.geometry.array import random_sparse
from asterism.units import Q_
from experiments.registry import config_hash


def test_config_hash_is_deterministic_and_key_order_independent():
    a = {"x": 1, "y": {"p": [1, 2], "q": "s"}, "run": {"seeds": 2, "seed_base": 5}}
    b = {"run": {"seed_base": 5, "seeds": 2}, "y": {"q": "s", "p": [1, 2]}, "x": 1}
    assert config_hash(a) == config_hash(b)
    assert config_hash({**a, "x": 2}) != config_hash(a)


def test_bookkeeping_keys_do_not_enter_the_hash():
    a = {"x": 1, "_source": "/a"}
    assert config_hash(a) == config_hash({"x": 1, "_source": "/b"})


def test_layout_screen_and_noise_are_bitwise_reproducible():
    def draw(seed):
        rng = np.random.default_rng(seed)
        ap = random_sparse(64, Q_(25.0, "mm"), rng)
        sc = sample_screen(2, 64, 64, 0.3, rng)
        n = sample((64, 64), 1e-3, rng)
        return ap.positions.magnitude, sc.gain_tx, sc.gain_rx, n

    for x, y in zip(draw(7), draw(7)):
        assert np.array_equal(x, y)
    assert not np.array_equal(draw(7)[0], draw(8)[0])


# The full-run bitwise check (two sweeps into separate roots give identical sha256 of Y
# and of the final residual per seed) lives in test_sweep.py::
# test_run_sweep_writes_cells_resumes_and_is_bitwise_reproducible.
