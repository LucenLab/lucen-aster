"""fullwave/tabulate.py: the wave solver's responses through a skull, as a transfer table.

The three tolerances are the brief's, fixed before the module existed:

    REFERENCE_TOL  the solver's free-space field, converted from two dimensions to the harness's
                   units and taken at the stencil's own wavenumber, is forward.steering per entry
    ONES_TOL       no skull: the table is one
    SPLINE_TOL     between nodes, the cubic spline of the table gives the two-way matrix the
                   solver gives there

Grids are small (0.5 MHz on a 400 um lattice: the 7.7 points per wavelength of the operating
point, sixteen elements, a 28 mm ROI); the same numbers at the operating point are measured by
E20 (experiments/bodies_skull.py) on its first seed.
"""

import copy
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from asterism.forward.steering import steering_matrix
from asterism.fullwave import tabulate as tb
from asterism.fullwave.screen import operator_error
from asterism.units import Q_
from experiments import fullwave_seed as fs
from experiments.forward_data import acoustics, build_aperture
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "patch_2mhz_na030_fullwave.yaml"

REFERENCE_TOL = 2e-2
ONES_TOL = 1e-9
SPLINE_TOL = 1e-3


def tiny(kind: str = "layered") -> dict:
    cfg = resolve_config(CONFIG)
    cfg["acoustics"]["frequency_mhz"] = 0.5
    cfg["array"]["n_elements"] = 16
    cfg["fullwave"].update({"dx_um": 400, "roi_point_um": 400, "pml_mm": 8.0,
                            "margin_mm": {"lateral": 5.0, "behind_array": 2.4, "beyond_focus": 2.4}})
    cfg["fullwave"]["skull"].update({"kind": kind, "roughness_rms_um": 200.0})
    return cfg


def harness_steering(cfg: dict, x_um: np.ndarray, depth_um: float) -> np.ndarray:
    lam, z, na = acoustics(cfg)
    pts = np.zeros((x_um.size, 3))
    pts[:, 0], pts[:, 2] = x_um, depth_um
    return steering_matrix(build_aperture(cfg, lam, z, na), Q_(pts, "um"), lam)


@pytest.fixture(scope="module")
def rough():
    cfg = tiny()
    return cfg, tb.responses(cfg, 3)


def test_the_operating_point_config_is_the_harness_patch_on_the_solver_nodes():
    cfg = resolve_config(CONFIG)
    assert cfg["scene"]["roi_mm"] == 28 and cfg["scene"]["kinds"] == ["centroid"] and cfg["operator"]["quadrature_um"] == 100
    assert "reading" not in cfg and "sweep" not in cfg
    e13 = resolve_config(ROOT / "configs" / "experiments" / "E13_fullwave_screen.yaml")["fullwave"]
    same = {k: v for k, v in e13.items() if k not in ("patch_mm", "checks")}
    assert cfg["fullwave"] == same                                 # E13's solver and E13's skulls
    geom = fs.geometry(cfg)
    assert geom.roi_x_um.size == 280 and geom.roi_x_um[0] == -13950.0 and geom.roi_x_um[-1] == 13950.0


def test_the_free_space_reference_is_the_harness_steering_at_the_stencils_wavenumber(rough):
    """G_ref sqrt(8 pi k / r) e^{i pi / 4} is exp(-i k r) cos(theta) / r: the far field of the
    solver's z-dipole, with cylindrical spreading exchanged for spherical. k is the stencil's own
    along each ray; at the nominal k the phase alone would be off by 9.5e-4 k r = 0.08 rad here."""
    cfg, r = rough
    A = harness_steering(cfg, r.x_um, float(r.depths_um[0]))
    err = np.abs(tb.reference_as_steering(cfg, r) - A) / np.abs(A)
    assert err.shape == (16, 70)
    assert err.max() < REFERENCE_TOL
    plain = np.abs(tb.reference_as_steering(cfg, r, dispersion=False) - A) / np.abs(A)
    assert plain.max() > 2.0 * err.max()                           # the correction is what makes them agree


def test_no_skull_gives_a_table_of_ones():
    cfg = tiny("none")
    r = tb.responses(cfg, 0)
    assert r.T.shape == (16, 70)
    assert np.max(np.abs(r.T - 1.0)) < ONES_TOL
    assert np.max(np.abs(r.T_plate - 1.0)) < ONES_TOL
    assert np.max(np.abs(tb.tabulate(cfg, 0) - 1.0)) < ONES_TOL


def test_the_three_responses_are_what_e13_solves(rough):
    cfg, r = rough
    geom = fs.geometry(cfg)
    G_true, n_unknowns = fs.one_way(cfg, geom, fs.medium(cfg, geom, 3))
    assert np.array_equal(r.G_true, G_true) and r.n_unknowns == n_unknowns
    assert np.array_equal(r.G_ref, fs.reference(cfg, geom))
    assert np.array_equal(r.G_plate, fs.plate_reference(cfg, geom))
    assert np.array_equal(r.x_um, geom.roi_x_um) and np.array_equal(r.element_x_um, geom.element_x_um)
    assert np.array_equal(tb.tabulate(cfg, 3), G_true / fs.reference(cfg, geom))
    assert 0.02 < np.mean(np.abs(r.T)) < 0.9                       # a skull attenuates
    slab = tb.responses(tiny("slab"), 3)
    assert np.array_equal(slab.G_plate, slab.G_true)               # the flat slab is its own plate
    assert np.array_equal(tb.responses(tiny("slab"), 4).G_true, slab.G_true)      # and has no realisation


def test_between_nodes_the_spline_of_the_table_is_the_solver(rough):
    """The table is used between its nodes through cubic splines (forward/transfer.py). Half-way
    between two nodes, where a spline is worst, the two-way matrix of a point source built from
    the splined table must be the one built from the solver's own value there."""
    cfg, r = rough
    mid = 0.5 * (r.x_um[:-1] + r.x_um[1:])
    direct = tb.responses(cfg, 3, x_um=mid)
    splined = CubicSpline(r.x_um, r.T, axis=1)(mid)
    A = harness_steering(cfg, mid, float(r.depths_um[0]))
    eps = operator_error(direct.T * A, splined * A)
    assert eps.shape == (69,)
    assert eps.max() < SPLINE_TOL
    assert tb.midnode_error(cfg, 3) == pytest.approx(eps.max(), rel=1e-9)


def test_depth_planes_stack_and_the_focal_plane_is_the_default(rough):
    cfg, r = rough
    planes = tb.responses(cfg, 3, depths_um=[36000.0, 40000.0])
    assert planes.T.shape == (2, 16, 70) and list(planes.depths_um) == [36000.0, 40000.0]
    assert np.allclose(planes.G_true[1], r.G_true, rtol=1e-12, atol=0.0)
    assert np.allclose(planes.T[1], r.T, rtol=1e-12, atol=0.0)
    assert not np.allclose(planes.T[0], r.T, rtol=1e-3)
    assert tb.tabulate(cfg, 3, depths_um=[36000.0, 40000.0]).shape == (2, 16, 70)
    with pytest.raises(ValueError, match="outside the grid"):
        tb.responses(cfg, 3, depths_um=[60000.0])


def test_a_seed_gives_the_same_bits_and_another_seed_another_skull(rough):
    cfg, r = rough
    again = tb.responses(copy.deepcopy(cfg), 3)
    assert np.array_equal(again.G_true, r.G_true) and np.array_equal(again.G_plate, r.G_plate)
    other = tb.responses(cfg, 4)
    assert not np.array_equal(other.G_true, r.G_true) and np.array_equal(other.G_plate, r.G_plate)


def test_the_cache_holds_the_same_bits_and_is_keyed_by_what_was_solved(rough, tmp_path, monkeypatch):
    cfg, r = rough
    cache = tmp_path / "tables"
    first = tb.responses(cfg, 3, cache=cache)
    files = sorted(p.name for p in cache.iterdir())
    assert len(files) == 3 and all(f.endswith(".npz") for f in files)          # true, reference, plate
    for name in ("G_true", "G_ref", "G_plate"):
        assert np.array_equal(getattr(first, name), getattr(r, name))

    def no_solve(*a, **k):
        raise AssertionError("the solver ran although the table was cached")

    monkeypatch.setattr(tb, "_solve", no_solve)
    tb._MEMO.clear()
    second = tb.responses(copy.deepcopy(cfg), 3, cache=cache)
    for name in ("G_true", "G_ref", "G_plate"):
        assert np.array_equal(getattr(second, name), getattr(r, name))
    assert second.n_unknowns == r.n_unknowns
    assert np.array_equal(tb.tabulate(cfg, 3, cache=cache), r.T)
    monkeypatch.undo()
    tb._MEMO.clear()
    tb.responses(cfg, 4, cache=cache)                               # another seed: one more file, the references are reused
    assert len(list(cache.iterdir())) == 4
    thicker = copy.deepcopy(cfg)
    thicker["fullwave"]["skull"]["thickness_mm"] = 6.4
    tb.responses(thicker, 3, cache=cache)                           # another skull: its own truth and its own plate
    assert len(list(cache.iterdir())) == 6
    tb.responses(cfg, 3, x_um=r.x_um[:5] + 200.0, cache=cache)      # other points: nothing is reused
    assert len(list(cache.iterdir())) == 9
    assert not (tmp_path / "nothing").exists()
    tb.responses(cfg, 3)                                            # no path: nothing is written anywhere
    assert len(list(cache.iterdir())) == 9
