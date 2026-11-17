"""The arithmetic of E32, E34 and E35 on data whose answer is known (no recording is read).

E31 and E33 are held by tests/test_recording.py: the point fit on synthetic wires, the gated
speckle sum against the trace path."""

import numpy as np
import pytest

from asterism.forward.noise import sample
from asterism.geometry.array import random_sparse
from asterism.io.recording import RawRecording
from asterism.units import Q_
from experiments import learned_null, real_noise, screen_field


def _blank(n_samples=2000, fs=16.0, f0=4.0, t0=1.0):
    ap = random_sparse(4, Q_(10.0, "mm"), np.random.default_rng(0))
    return RawRecording.from_arrays(ap, np.zeros((1, 4, 4, n_samples)), Q_(fs, "MHz"), Q_(f0, "MHz"), Q_(1540.0, "m/s"),
                                    Q_(t0, "us"))


def test_range_gates_lie_side_by_side_inside_the_middle_of_the_record_or_are_refused():
    rec = _blank()                                             # 1 us to 126 us; a period is 0.25 us
    gates = real_noise.range_gates(rec, 20, 12.0, 0.8)
    edges = np.array([g.to("us").magnitude for g in gates])
    assert edges.shape == (20, 2) and np.allclose(edges[:, 1] - edges[:, 0], 3.0)
    assert np.all(edges[1:, 0] >= edges[:-1, 1])                                   # no overlap
    assert edges[0, 0] >= 1.0 + 0.1 * 125.0 and edges[-1, 1] <= 126.0 - 0.1 * 125.0
    with pytest.raises(ValueError, match="do not fit"):
        real_noise.range_gates(rec, 40, 12.0, 0.8)


def test_a_null_learned_on_half_the_frames_reaches_the_noise_when_the_variation_has_few_directions():
    """Ten frames = a fixed matrix + two directions with new coefficients each frame + noise:
    four learned directions hold both, and the held-out rejection is within the mark's 6 dB of
    the limit. It is not AT the limit: directions learned from five noisy frames carry those
    frames' noise back into the test frames, about as much again (3 dB)."""
    rng = np.random.default_rng(1)
    m, sigma = 24, 0.05
    still = sample((m, m), 1.0, rng)
    modes = np.stack([sample((m, m), 1.0, rng) for _ in range(2)])
    Y = np.stack([still + np.tensordot(rng.normal(size=2), modes, axes=1) + sample((m, m), sigma, rng) for _ in range(10)])
    frames = np.arange(10)
    out = learned_null.split_rejection(Y, frames[0::2], frames[1::2], sigma**2)
    assert out["rejection_db_by_rank"][0] < out["rejection_db_by_rank"][1] - 3.0     # one direction is not enough
    assert out["limit_db"] > 25.0 and 0.0 < out["shortfall_db"] < 6.0
    assert learned_null.second_difference_variance(Y) > 10 * sigma**2                 # an upper bound, and a loose one


def test_a_null_learned_on_frames_that_share_nothing_removes_nothing():
    rng = np.random.default_rng(2)
    Y = np.stack([sample((24, 24), 1.0, rng) for _ in range(10)])
    frames = np.arange(10)
    out = learned_null.split_rejection(Y, frames[0::2], frames[1::2], 0.05**2)
    assert 0.0 <= out["rejection_db"] < 0.2 and out["shortfall_db"] > 20.0
    assert out["deviation_over_matrix_db"] == pytest.approx(10 * np.log10(1.2), abs=0.5)   # a frame and a mean of five


def test_the_data_folder_is_named_by_the_config_and_found_in_either_layout(tmp_path):
    """``recordings.data_dir``: absolute, or relative to the repository, and required of every
    config of the track. A file is found as fetch_recordings.py --dest leaves it, or under
    external/recordings of a folder laid out as the repository's data/; nowhere else."""
    from experiments import real_data
    from experiments.registry import resolve_config

    assert real_data.data_dir({"recordings": {"data_dir": str(tmp_path)}}) == tmp_path
    assert real_data.data_dir({"recordings": {"data_dir": "some/where"}}) == real_data.ROOT / "some" / "where"
    with pytest.raises(KeyError, match="data_dir"):
        real_data.data_dir({"recordings": {"dir": str(tmp_path)}})
    for name in ("E31_point_target", "E32_noise", "E33_speckle", "E34_learned_null", "E35_screen_field"):
        cfg = resolve_config(real_data.ROOT / "configs" / "experiments" / f"{name}.yaml")
        assert real_data.data_dir(cfg).is_absolute()
    entry = real_data.catalogue()["c52v_point_fsa"]
    direct = tmp_path / "fetched" / entry.deposit / entry.path
    nested = tmp_path / "data" / "external" / "recordings" / entry.deposit / entry.path
    for f in (direct, nested):
        f.parent.mkdir(parents=True)
        f.write_bytes(b"")
    assert real_data.recording_path("c52v_point_fsa", tmp_path / "fetched") == direct
    assert real_data.recording_path("c52v_point_fsa", tmp_path / "data") == nested
    with pytest.raises(FileNotFoundError, match="c52v_point_fsa"):
        real_data.recording_path("c52v_point_fsa", tmp_path)


def test_screens_that_are_one_screen_differ_by_their_noise_and_unrelated_ones_by_their_size():
    rng = np.random.default_rng(3)
    screen = 0.5 * rng.normal(size=128)

    def wire(x, phase):
        return {"position_mm": [x, 0.0, 50.0], "phase": phase}

    same = [wire(0.0, screen + 0.05 * rng.normal(size=128) + 0.7), wire(10.0, screen + 0.05 * rng.normal(size=128))]
    (pair,) = screen_field.pairs(same)
    assert pair["separation_mm"] == pytest.approx(10.0) and pair["n_common"] == 128
    assert pair["difference_rms_rad"] == pytest.approx(0.05 * np.sqrt(2.0), rel=0.2)      # the common phase is taken out
    assert pair["ratio_to_unrelated"] < 0.15
    other = [wire(0.0, screen), wire(10.0, 0.5 * rng.normal(size=128))]
    assert screen_field.pairs(other)[0]["ratio_to_unrelated"] == pytest.approx(1.0, abs=0.15)
    blind = [wire(0.0, np.where(np.arange(128) < 100, screen, np.nan)), wire(10.0, np.where(np.arange(128) > 80, screen, np.nan))]
    assert screen_field.pairs(blind) == []                                                # too few elements see both
