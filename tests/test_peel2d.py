"""Peeling on a patch: (a) the one-row peel is the 1-D peel, position for position; (b) a lone
centroid at 60 dB attains its bound on each axis; (c) the matrix-free map and the top-64
re-scoring equal brute-force detection on a 50 x 50 grid; a small ladder in the plane; the
E14 body on a config small enough for a test.
"""

from pathlib import Path

import numpy as np
import pytest

from asterism.estimator import detect2d, fit2d, whiten2d
from asterism.estimator.detect import _local_maxima
from asterism.estimator.peel import PeelConfig, peel
from asterism.estimator.peel2d import peel as peel2d
from asterism.estimator.whiten import extend_with_leak
from asterism.forward.operator2d import Operator2D
from asterism.forward.primitives import generate_scene
from asterism.forward.primitives2d import Centroid2D, Scene2D
from asterism.metrics.depth2d import ell_realised
from asterism.units import Q_
from experiments.registry import resolve_config
from helpers import KC, KMAX, LAM, PROFILE, W_UM, Z, assemble, make_operator, make_whitener
from helpers2d import W2D, assemble2d, brute_detection, brute_force, patch_operator

CFG = PeelConfig(gate_z_db=14.0, ell_max=12, split_guard=False, kinds=("centroid",))
TOL = 1e-10                      # acceptance (a) and (c): relative, fixed before the first run

# three levels, 12 / 6 / 3 nm, 8 w apart or more on the 20 x 20 mm patch
SCENE = [Centroid2D(Q_(-6000.0, "um"), Q_(-6000.0, "um"), 12.0 * np.exp(0.3j), 0),
         Centroid2D(Q_(6000.0, "um"), Q_(-6000.0, "um"), 6.0 * np.exp(1.1j), 1),
         Centroid2D(Q_(0.0, "um"), Q_(6000.0, "um"), 3.0 * np.exp(-2.0j), 2)]
LONE = Centroid2D(Q_(1234.5, "um"), Q_(-777.0, "um"), 12.0 * np.exp(0.7j), 0)


@pytest.fixture(scope="module")
def op():
    return patch_operator()


@pytest.fixture(scope="module")
def W(op):
    return whiten2d.build_whitener(op, KC, KMAX)


# -- (a) the one-row peel is the 1-D peel -----------------------------------------------------

def test_one_row_peel_reproduces_the_1d_peel_positions():
    """The 3-level ladder of test_peel.py, at 72 and at 48.3 dB, peeled by peel.peel and --
    behind a 2-D operator with the same collinear aperture and a one-row grid -- by
    peel2d.peel: the same number of peels, the same stop, positions equal to 1e-10."""
    op1 = make_operator()
    W1 = make_whitener(op1)
    op2 = Operator2D(op1.aperture_tx, op1.aperture_rx, LAM, Z, Q_([[-30.0, 30.0], [0.0, 0.0]], "mm"),
                     spacing=Q_(50.0, "um")).with_gains(op1.gain_tx, op1.gain_rx)
    W2 = whiten2d.build_whitener(op2, KC, KMAX)
    cfg = {"scene": {"kinds": ["centroid"], "n_levels": 3, "roi_mm": 60, "margin_w": 2,
                     "gamma": 0.5, "amplitude_model": "ladder"}}
    scene = generate_scene(cfg, W_UM, np.random.default_rng(7), w_profile=PROFILE)
    for rho, seed in ((72.0, 5), (48.3, 6)):
        Y, sigma, _, _ = assemble(op1, W1, list(scene.primitives), rho, np.random.default_rng(seed))
        t1 = peel(Y, op1, W1, Q_(op1.grid, "um"), sigma, W_UM, CFG)
        t2 = peel2d(Y, op2, W2, Q_(op2.grid, "um"), sigma, W_UM, CFG)
        assert t1.ell >= 3 and t2.ell == t1.ell and t2.stop_reason == t1.stop_reason
        x1, p2 = t1.positions().to("um").magnitude, t2.positions().to("um").magnitude
        assert np.allclose(p2[:, 0], x1, rtol=TOL, atol=TOL) and not p2[:, 1].any()
        assert np.allclose(t2.residual_snr_db, t1.residual_snr_db, rtol=1e-9, atol=1e-9)
        assert all(g.score < 1e-6 for g in t2.fits)


# -- (b) the bound is attained on each axis ---------------------------------------------------

def test_lone_centroid_at_60_db_attains_its_crb_on_each_axis(op, W):
    """Invariant 5 on a patch: one centroid at 60 dB through a screen, 400 seeds. On x and on
    y the rms position error is within 10 % of the concentrated 2-D bound (and not below it
    by more than 10 %), and the bias is within 3 standard errors."""
    grid = Q_(op.grid, "um")
    errs, crbs = [], []
    for s in range(400):
        Y, sigma, _ = assemble2d(op, W, [LONE], 60.0, np.random.default_rng(1000 + s))
        r = W.apply(Y)
        em = detect2d.evidence_map(r, op, W, grid, sigma)
        f = fit2d.profile_likelihood(r, detect2d.strongest_isolated({"centroid": em}, grid, W2D, ("centroid",)),
                                     op, W, sigma)
        assert f.converged
        errs.append([f.theta.x.magnitude - 1234.5, f.theta.y.magnitude + 777.0])
        crbs.append(f.position_std.magnitude)
    errs, crbs = np.asarray(errs), np.asarray(crbs)
    ratio = np.sqrt(np.mean(errs**2, axis=0)) / np.mean(crbs, axis=0)
    assert np.all(ratio <= 1.10), f"rms/CRB (x, y) = {ratio}"
    assert np.all(ratio >= 0.90), f"rms/CRB (x, y) = {ratio}: below the bound"
    assert np.all(np.abs(errs.mean(axis=0)) < 3 * errs.std(axis=0) / np.sqrt(errs.shape[0]))


def test_one_centroid_at_48_db_is_one_correct_peel(op, W):
    Y, sigma, noise = assemble2d(op, W, [LONE], 48.3, np.random.default_rng(1))
    tr = peel2d(Y, op, W, Q_(op.grid, "um"), sigma, W2D, CFG)
    assert tr.ell == 1 and tr.stop_reason == "gate"
    f = tr.fits[0]
    err = np.array([f.theta.x.magnitude - 1234.5, f.theta.y.magnitude + 777.0])
    assert np.all(np.abs(err) < 4 * f.position_std.magnitude)
    assert abs(f.theta.amplitude) == pytest.approx(12.0, rel=0.02)
    assert f.converged and f.score < 1e-6
    # The gate reads the evidence at a NODE. On this test's 400 um grid the nearest node is
    # 242 um (0.19 w) from the source, which costs 0.8 dB of the 48.3; the fitted evidence
    # is the full figure. (At the operating point's 100 um the worst case is 0.08 dB.)
    assert 47.0 < tr.residual_snr_db[0] < 48.5 and tr.residual_snr_db[-1] < 14.0
    assert 20 * np.log10(f.evidence) == pytest.approx(48.3, abs=0.3)
    # invariant 3: one peel leaves the nulled noise; invariant 4: the residue is orthogonal
    r_after = W.apply(Y) - fit2d.nulled_model(f, op, W)
    assert 0.9 < np.linalg.norm(r_after) / np.linalg.norm(W.apply(noise)) < 1.1
    assert tr.orthogonality[0][0] < 1e-10 and tr.orthogonality[0][2] < 1e-6


def test_three_level_ladder_on_the_patch(op, W):
    """12, 6 and 3 nm at 40 dB: the peel finds all three, strongest first, each within w/10."""
    truth = Q_(np.array([[p.x.magnitude, p.y.magnitude] for p in SCENE]), "um")
    Scene2D(tuple(SCENE), W2D, 0.5)                                   # the scene obeys the separation rule
    Y, sigma, _ = assemble2d(op, W, SCENE, 40.0, np.random.default_rng(5))
    tr = peel2d(Y, op, W, Q_(op.grid, "um"), sigma, W2D, CFG)
    assert ell_realised(tr.positions(), truth, W2D) == 3
    assert tr.stop_reason == "gate" or tr.stop_reason.startswith("residue")
    assert all(g.score < 1e-6 and g.converged for g in tr.fits[:3])
    assert np.allclose(tr.positions().magnitude[:3], truth.magnitude, atol=W2D.magnitude / 10)   # peel order = level order
    assert [abs(g.theta.amplitude) for g in tr.fits[:3]] == pytest.approx([12.0, 6.0, 3.0], rel=0.1)


def test_empty_patch_finds_nothing_at_the_operating_gate(op, W):
    ref = Centroid2D(Q_(0.0, "um"), Q_(0.0, "um"), 12.0, 0)             # only to define sigma at 48.3 dB
    Y, sigma, _ = assemble2d(op, W, [ref], 48.3, np.random.default_rng(3))
    tr = peel2d(Y - op.K(ref), op, W, Q_(op.grid, "um"), sigma, W2D, CFG)
    assert tr.ell == 0 and tr.stop_reason == "gate" and tr.residual_snr_db[0] < 14.0


def test_stage_one_refuses_what_it_does_not_carry(op, W):
    Y = np.zeros(op.shape, dtype=complex)
    for bad in (PeelConfig(gate_z_db=14.0, ell_max=4, split_guard=True, kinds=("centroid",)),
                PeelConfig(gate_z_db=14.0, ell_max=4, split_guard=False, refit=True, kinds=("centroid",)),
                PeelConfig(gate_z_db=14.0, ell_max=4, split_guard=False, kinds=("centroid", "blob"))):
        with pytest.raises(NotImplementedError):
            peel2d(Y, op, W, Q_(op.grid, "um"), 1.0, W2D, bad)
    with pytest.raises(NotImplementedError):
        detect2d.evidence_map(Y, op, W, Q_(op.grid, "um"), 1.0, "boundary")


# -- (c) the matrix-free map and the re-scoring equal brute force -----------------------------

def test_matrix_free_map_equals_brute_force_on_a_50_x_50_grid(op, W):
    """Unextended null: the map itself is the brute-force evidence at all 2500 nodes, the
    re-scored peaks are its 64 highest local maxima, and the detection is the same."""
    assert op.grid_shape == (50, 50) and W.n_clutter_modes == 37
    grid = Q_(op.grid, "um")
    Y, sigma, _ = assemble2d(op, W, SCENE, 40.0, np.random.default_rng(5))
    r = W.apply(Y)
    em = detect2d.evidence_map(r, op, W, grid, sigma)
    bf = brute_force(r, op, W, sigma)
    # The map's numerator is <E_j, r>, brute force's is <Pi E_j, r>; they differ by what one
    # pass of the projector leaves of the clutter in r, 1e-16 of a clutter that is ~1e8 times
    # the noise on a patch (a density times an area in um**2). Hence 1e-6 here, 1e-10 below.
    assert em.exact and np.allclose(em.values, bf, rtol=1e-6, atol=1e-6 * bf.max())
    lm = detect2d.local_maxima(bf, op.grid_shape)
    assert len(lm) > detect2d.RESCORE_TOP and len(em.peaks) == detect2d.RESCORE_TOP
    assert all(val == pytest.approx(bf[j], rel=TOL) for val, j in em.peaks)
    assert sorted(j for _, j in em.peaks) == sorted(lm[np.argsort(-bf[lm])[:detect2d.RESCORE_TOP]].tolist())
    got, want = detect2d.strongest_isolated({"centroid": em}, grid, W2D, ("centroid",)), brute_detection(bf, op, W2D)
    assert (got.node, got.isolated) == (want.node, want.isolated) and got.node == int(np.argmax(bf))
    assert got.evidence == pytest.approx(want.evidence, rel=TOL)
    assert detect2d.residual_snr_db(r, op, W, grid, sigma) == pytest.approx(20 * np.log10(bf.max()), abs=1e-9)


def test_rescoring_with_a_leak_extended_null_equals_brute_force_detection():
    """A screen mis-calibrated by 1.9e-3 and two iterations of the leak projection: the null
    has grown several-fold, the ranking map (base columns only) is no longer the evidence,
    and detection after top-64 re-scoring is still the brute-force detection at every step of
    a peel -- each re-scored value exact, each at a local maximum of the exact map."""
    true = patch_operator()
    rng = np.random.default_rng(11)
    n = true.shape[0]
    e_tx = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2.0)
    e_rx = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2.0)
    est = true.with_gains(true.gain_tx * (1 + 1.9e-3 * e_tx), true.gain_rx * (1 + 1.9e-3 * e_rx))
    W0 = whiten2d.build_whitener(est, KC, KMAX)
    Y, sigma, _ = assemble2d(est, W0, SCENE, 40.0, np.random.default_rng(5), op_true=true)
    W = extend_with_leak(W0, Y, iterations=2)
    assert detect2d.base_columns(W) == W0.n_clutter_modes == 37 and W.n_clutter_modes > 3 * W0.n_clutter_modes
    grid = Q_(est.grid, "um")
    r = W.apply(Y)
    for step in range(3):
        em = detect2d.evidence_map(r, est, W, grid, sigma)
        bf = brute_force(r, est, W, sigma)
        assert not em.exact
        if step == 0:
            assert np.max(np.abs(em.values - bf)) > 1e-2 * bf.max()            # the ranking is not the evidence
            assert np.all(em.values <= bf * (1 + 1e-9) + 1e-9 * bf.max())      # it under-estimates it
        assert all(val == pytest.approx(bf[j], rel=TOL) for val, j in em.peaks)       # re-scored exactly
        lm = set(detect2d.local_maxima(bf, est.grid_shape).tolist())
        assert all(j in lm for _, j in em.peaks)                               # ... at exact local maxima
        got = detect2d.strongest_isolated({"centroid": em}, grid, W2D, ("centroid",))
        want = brute_detection(bf, est, W2D)
        assert (got.node, got.isolated) == (want.node, want.isolated) and got.node == int(np.argmax(bf))
        assert got.evidence == pytest.approx(want.evidence, rel=TOL)
        f = fit2d.profile_likelihood(r, got, est, W, sigma)
        r = r - fit2d.nulled_model(f, est, W)
    # a whitener extended again from the same base reuses the cached coefficient table
    table = est.__dict__["_detect2d_cache"]["base"][2]
    W_again = extend_with_leak(W0, Y, iterations=1)
    detect2d.evidence_map(W_again.apply(Y), est, W_again, grid, sigma)
    assert est.__dict__["_detect2d_cache"]["base"][2] is table


def test_local_maxima_use_the_8_neighbourhood_and_the_1d_tie_rule():
    v = np.zeros((5, 6))
    v[1, 1], v[1, 2], v[3, 4], v[4, 0] = 3.0, 3.0, 2.0, 1.0       # a tie: the earlier node wins, as in 1-D
    v[2, 3] = 2.5                                                 # a diagonal neighbour of (1, 2) and of (3, 4)
    nodes = detect2d.local_maxima(v.reshape(-1), v.shape).tolist()
    assert 1 * 6 + 1 in nodes and 1 * 6 + 2 not in nodes
    assert 3 * 6 + 4 not in nodes and 2 * 6 + 3 not in nodes and 4 * 6 + 0 in nodes
    row = np.array([0.0, 2.0, 1.0, 1.0, 3.0, 0.5])
    assert detect2d.local_maxima(row, (1, 6)).tolist() == _local_maxima(row).tolist() == [1, 4]


# -- E14 at a size a test can afford ----------------------------------------------------------

def tiny_config() -> dict:
    """E14 with 24 elements, the 20 mm patch at 500 um, 2 draws, 2 arms, a 2-level ladder."""
    cfg = resolve_config(Path(__file__).resolve().parents[1] / "configs" / "experiments" / "E14_null_cost_2d.yaml")
    cfg["array"]["n_elements"] = 24
    cfg["operator"]["quadrature_um"] = 500
    cfg["scene"]["n_levels"] = 2
    cfg["null_cost"].update({"draws": 2, "spectrum_nodes": 16,
                             "arms": {"clutter.k_c_cycles_per_mm": [0.18, 0.27], "array.shape": ["disc", "square"]}})
    cfg["sweep"] = {"noise.rho_agg_db": [26, 44]}
    cfg["run"].update({"seeds": 2, "seed_base": 0, "n_workers": 1})
    return cfg


def test_null_cost_record_is_the_projection_loss_node_by_node():
    from experiments import null_cost2d
    from experiments.forward_data2d import acoustics, build_aperture, operator_for
    cfg = tiny_config()
    rec, raw = null_cost2d.run_seed(cfg, 3)
    lam, z, na = acoustics(cfg)
    op = operator_for(cfg, build_aperture({**cfg, "array": {**cfg["array"], "layout_seed": 3}}, lam, z, na), lam, z)
    W = whiten2d.build_whitener(op, KC, KMAX)
    f = np.array([1.0 - np.linalg.norm(W.apply_model(op.node_response(j))) ** 2 / op.node_norm2[j] for j in range(op.n_nodes)])
    assert rec["n_nodes"] == 1600 and rec["n_clutter_modes"] == 37 and rec["n_elements"] == 24
    assert rec["mean_fraction"] == pytest.approx(f.mean(), rel=1e-9)
    assert rec["mean_db"] == pytest.approx(-10 * np.log10(1 - f.mean()), rel=1e-9)
    assert rec["max_db"] == pytest.approx(-10 * np.log10(1 - f.max()), rel=1e-9)
    assert rec["on_axis_db"] > 0 and len(rec["corner_db"]) == 4 and rec["worst_corner_db"] == max(rec["corner_db"])
    assert rec["formula_db"] == pytest.approx(0.238, abs=0.001)                  # (k_c / k_max)**2, whatever the area
    assert rec["formula_grid_db"] == pytest.approx(0.216, abs=0.002)
    assert raw["loss_fraction_blocks"].shape == (20, 20) and raw["loss_fraction_blocks"].mean() == pytest.approx(f.mean())
    assert null_cost2d.run_seed(cfg, 3)[0] == rec                                 # a draw is a function of its seed
    lognormal = null_cost2d.run_seed({**cfg, "null_cost": {**cfg["null_cost"], "screen": "lognormal"}}, 3)[0]
    assert lognormal["mean_db"] != rec["mean_db"]


def test_e14_judges_the_patch_mean_by_the_fixed_tolerance(tmp_path):
    """The whole body on the tiny config: both arms share the reference cell, the verdict is
    |mean - 0.238| <= tolerance on the reference cell's mean over draws, and a config that
    does not list the claim judges nothing."""
    from experiments.library import EXPERIMENTS
    cfg = tiny_config()
    m = EXPERIMENTS["E14"](cfg, tmp_path / "a", None)
    ref = m["reference"]
    assert [a["reference"] for a in m["arms"]["clutter.k_c_cycles_per_mm"]] == [True, False]
    assert m["arms"]["array.shape"][0]["hash"] == m["arms"]["clutter.k_c_cycles_per_mm"][0]["hash"] == ref["hash"]
    assert len(list((tmp_path / "a" / "null_cost" / "cells").iterdir())) == 3
    assert len(list((tmp_path / "a" / "ladder" / "cells").iterdir())) == 2
    c = m["claims"]["D1-null-cost-patch"]
    assert c["quoted"] == 0.238 and c["measured"] == ref["mean_db"]["mean"] and c["ci95"] == ref["mean_db"]["ci95"]
    assert ref["tolerance_db"] == 0.1 and c["agrees"] == (abs(c["measured"] - 0.238) <= 0.1)
    assert (m["supports"] == ["D1-null-cost-patch"]) == c["agrees"] and (m["refutes"] == ["D1-null-cost-patch"]) != c["agrees"]
    assert ref["difference_db"] == pytest.approx(c["measured"] - 0.238)
    lad = m["ladder"]
    assert [r["rho_agg_db"] for r in lad["rows"]] == [26.0, 44.0] and lad["n_levels"] == 2
    assert lad["rows"][1]["ell_mean"] >= lad["rows"][0]["ell_mean"]
    assert lad["expected_mean_ell"]["srf_independent"] == [2.0, 2.0] and lad["expected_mean_ell"]["appendix"] == [1.5, 2.0]
    silent = EXPERIMENTS["E14"]({**cfg, "supports": []}, tmp_path / "b", None)
    assert silent["claims"] == {} and silent["supports"] == [] and silent["refutes"] == []
    assert silent["reference"]["mean_db"] == ref["mean_db"]
    # invariant 9 on the patch: a second run, into another root, repeats every number bit for bit
    assert [(r["ell"], r["mean_abs_error_um"]) for r in silent["ladder"]["rows"]] == \
           [(r["ell"], r["mean_abs_error_um"]) for r in lad["rows"]]
    with pytest.raises(ValueError, match="geometry.dim"):
        EXPERIMENTS["E14"]({**cfg, "geometry": {"dim": 1}}, tmp_path / "c", None)
