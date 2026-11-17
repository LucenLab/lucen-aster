"""asterism.tissue: the matrix of a scatterer set, its change under a displacement, band-limited
fields at scatterer positions, and the nulls a medium with speckle needs. These helpers were
experiment code (E11, E12) before; the tests pin what the experiments rely on."""

import ast
from pathlib import Path

import numpy as np
import pytest

from asterism.estimator.whiten import build_whitener
from asterism.forward.clutter import band_modes, mode_count_1d, sample_field
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.operator import Operator
from asterism.forward.skull import sample_screen
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, k_max, wavelength
from asterism.synth.scatter import diffuse, displaced, isolated, sheet
from asterism.tissue.fields import field_at, modes_at
from asterism.tissue.medium import axial, direct_matrix, linear_change
from asterism.tissue.nulls import learned_whitener, rejection_db
from asterism.units import Q_

ROOT = Path(__file__).resolve().parents[1]
LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")
KC = Q_(0.18, "cycle_per_mm")
K_NM = 2 * np.pi / 770.0e3                    # wavenumber per nm


def _op(n=24, seed=0):
    ap = random_sparse(n, aperture_from_na(0.30, Z), np.random.default_rng(seed))
    sc = sample_screen(1, n, n, 0.3, np.random.default_rng(seed + 1))
    return Operator(ap, ap, LAM, Z, ROI).with_gains(sc.gain_tx[0], sc.gain_rx[0])


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _clutter(op, rng):
    return sample_field(Q_(op.grid, "um"), KC, Q_(8.0, "nm"), rng).to("nm").magnitude[0]


def test_direct_matrix_is_the_operator_for_a_point_and_for_a_sheet():
    op = _op()
    g = (op.gain_tx, op.gain_rx)
    for x_um in (0.0, 9000.0, -21000.0):
        Y = direct_matrix(op.aperture_tx, LAM, isolated(Q_(x_um, "um"), Z, chi=0.7 - 0.2j), *g)
        assert _rel(Y, (0.7 - 0.2j) * op.point_response(x_um)) < 1e-12
    density = np.random.default_rng(3).normal(size=op.n_nodes)
    Ys = direct_matrix(op.aperture_tx, LAM, sheet(Q_(op.grid, "um"), Z, density=density), *g)
    assert _rel(Ys, op.response(density)) < 1e-12


def test_linear_change_is_the_displacement_kernel_and_misses_the_exact_change_by_k_u():
    """On a sheet the linear change of a nodal field is DisplacementOperator.response; the exact
    one-sided change differs by the quadratic term, k u of it (6.5e-5 at 8 nm)."""
    op = _op()
    field = _clutter(op, np.random.default_rng(5))
    medium = sheet(Q_(op.grid, "um"), Z)
    g = (op.gain_tx, op.gain_rx)
    lin = linear_change(op.aperture_tx, LAM, medium, field, 6.0, *g)
    assert _rel(lin, DisplacementOperator(op, h=Q_(6.0, "nm")).response(field)) < 1e-9
    exact = direct_matrix(op.aperture_tx, LAM, displaced(medium, axial(field)), *g) - direct_matrix(op.aperture_tx, LAM, medium, *g)
    k_u = K_NM * float(np.sqrt(np.mean(field**2)))
    assert 0.2 * k_u < _rel(exact, lin) < 5.0 * k_u
    half = direct_matrix(op.aperture_tx, LAM, displaced(medium, axial(field / 2)), *g) \
        - direct_matrix(op.aperture_tx, LAM, displaced(medium, axial(-field / 2)), *g)
    assert _rel(half, lin) < 0.05 * k_u                        # a symmetric pair has no quadratic term


def test_axial_takes_one_shift_or_one_per_scatterer():
    assert axial(12.0).to("nm").magnitude.tolist() == [0.0, 0.0, 12.0]
    per = axial([1.0, -2.0, 3.0]).to("nm").magnitude
    assert per.shape == (3, 3) and per[:, 2].tolist() == [1.0, -2.0, 3.0] and not per[:, :2].any()


def test_field_at_is_exact_on_and_between_nodes_and_refuses_a_field_out_of_band():
    op = _op()
    rng = np.random.default_rng(7)
    field = _clutter(op, rng)
    assert np.allclose(field_at(op.grid, op.grid, field, KC), field, rtol=0, atol=1e-10)
    modes = band_modes(Q_(op.grid, "um"), KC)
    coef = np.linalg.lstsq(modes.T, field, rcond=None)[0]
    x = rng.uniform(op.grid[0], op.grid[-1], size=40)
    assert modes_at(x, op.grid, KC).shape == (modes.shape[0], 40)
    assert np.allclose(field_at(x, op.grid, field, KC), coef @ modes_at(x, op.grid, KC), rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="not in the span"):
        field_at(x, op.grid, rng.normal(size=op.n_nodes), KC)


def test_a_null_learned_on_the_same_speckle_removes_new_clutter_and_the_modelled_null_does_not():
    op = _op()
    rng = np.random.default_rng(11)
    speckle = diffuse(op.roi, Z, 4 * op.n_nodes, rng)
    x_s = speckle.positions.to("um").magnitude[:, 0]
    n_modes = band_modes(Q_(op.grid, "um"), KC).shape[0]
    n_signal = mode_count_1d(k_max(LAM, 0.30), Q_(op.n_nodes * op.dx, "um"))
    g = (op.gain_tx, op.gain_rx)
    others = [field_at(x_s, op.grid, _clutter(op, rng), KC) for _ in range(2 * n_modes)]
    W, tail = learned_whitener(op.aperture_tx, LAM, speckle, others, n_modes, *g, n_signal)
    assert W.basis.shape == (op.shape[0] * op.shape[1], n_modes) and tail < 1e-3
    new = field_at(x_s, op.grid, _clutter(op, rng), KC)
    dY = direct_matrix(op.aperture_tx, LAM, displaced(speckle, axial(new)), *g) - direct_matrix(op.aperture_tx, LAM, speckle, *g)
    assert rejection_db(W, dY) > 60.0
    assert rejection_db(build_whitener(op, KC, k_max(LAM, 0.30)), dY) < 6.0


def test_synth_stays_below_tissue_and_forward():
    for path in (ROOT / "src" / "asterism" / "synth").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in getattr(node, "names", [])] \
                if isinstance(node, ast.Import) else []
            assert not any("tissue" in n or "forward" in n for n in names), (path.name, names)
