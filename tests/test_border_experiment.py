"""E26: the per-seed body of the border experiment on a config a test can afford (32 elements,
a 400 um patch grid for the null), the cell summary, and the rule the claim is judged by.

The rule is the brief's, fixed before any run: C4-boundary-precision agrees only if (b) the
exponent of the RMS error in L over the seven lengths is -0.5 +- 0.05 under the per-cell
reading AND (c) the quoted 0.32 um lies in the 95 % interval of the RMS error at the reference
cell. ``passed`` is (a): every cell has rms / CRB in [0.9, 1.1].
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from asterism.estimator import whiten2d
from asterism.forward.skull import sample_screen
from asterism.geometry.na import k_max
from asterism.units import Q_
from experiments import border_seed
from experiments.bodies_geometry import BODIES, e26_border_precision, judge_border
from experiments.forward_data2d import acoustics, operator_for
from experiments.library import EXPERIMENTS
from experiments.registry import resolve_config
from experiments.sweep import cells_of

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "E26_border_precision.yaml"


def small(**border) -> dict:
    cfg = resolve_config(CONFIG)
    cfg["array"]["n_elements"] = 32
    cfg["operator"]["quadrature_um"] = 400            # the patch grid the null is built on: 50 x 50 nodes
    cfg["run"].update({"seeds": 2, "seed_base": 0, "n_workers": 1})
    cfg["border"].update({"draws": 20, **border})
    cfg.pop("sweep", None)
    return cfg


def test_the_config_is_the_experiment_the_brief_fixed():
    cfg = resolve_config(CONFIG)
    assert cfg["experiment"] == "E26" and cfg["reading"] == "tissue" and cfg["supports"] == ["C4-boundary-precision"]
    assert cfg["geometry"]["dim"] == 2 and cfg["noise"]["rho_agg_db"] == 48.3
    assert cfg["sweep"]["border.length_mm"] == [2.5, 3.5, 5, 7, 10, 14, 20]
    assert cfg["sweep"]["border.transition_um"] == [50, 100, 300]
    assert len(cells_of(cfg)) == 7 * 2 * 2 * 2 * 3
    assert cfg["run"]["seeds"] * cfg["border"]["draws"] == 1000
    assert EXPERIMENTS["E26"] is BODIES["E26"] is e26_border_precision


def test_a_seed_is_reproducible_and_realises_the_snr_it_was_asked_for():
    cfg = small(length_mm=2.5)
    a, raw = border_seed.run_seed(cfg, 3)
    b, _ = border_seed.run_seed(cfg, 3)
    assert a == b                                                     # bitwise: same seed, same record
    assert border_seed.run_seed(cfg, 4)[0]["errors_um"] != a["errors_um"]
    assert a["rho_cell_db"] == pytest.approx(48.3, abs=1e-9) and a["rho_total_db"] > 48.3
    assert len(a["errors_um"]) == len(a["crb_um"]) == 20 and a["converged_fraction"] == 1.0
    assert np.array_equal(raw["errors_um"], np.asarray(a["errors_um"]))
    assert a["strip_half_um"] == 1700.0 and a["n_rows"] == 1 + 136
    assert a["w_um"] == pytest.approx(1309.0, rel=0.005)             # helpers2d.W2D: the 32-element disc
    # one clutter field per screen is in the data and does not reach the row-space coordinates
    assert a["clutter_over_sigma"] > 10.0 and a["clutter_leak_over_sigma"] < 1e-6
    # every unknown costs: all known <= known phase <= free phase, at the nominal border
    assert a["bound_um"]["all_known"] <= a["bound_um"]["known"] <= a["bound_um"]["unknown"]
    total, _ = border_seed.run_seed(small(length_mm=2.5, snr="total"), 3)
    assert total["rho_total_db"] == pytest.approx(48.3, abs=1e-9) and total["rho_cell_db"] < 48.3
    assert total["sigma"] > a["sigma"]


def test_without_a_null_there_is_no_clutter_and_the_snr_is_the_raw_matched_filter():
    rec, _ = border_seed.run_seed(small(length_mm=2.5, clutter_null="none", phase="known"), 3)
    assert rec["rho_cell_db"] == pytest.approx(48.3, abs=1e-9)
    assert rec["clutter_over_sigma"] == 0.0 and rec["null_loss_cell_db"] == 0.0 and rec["n_clutter_modes"] == 0
    with pytest.raises(ValueError, match="clutter_null"):
        border_seed.run_seed(small(clutter_null="learned"), 0)
    with pytest.raises(ValueError, match="snr"):
        border_seed.run_seed(small(snr="per_edge"), 0)


def test_the_screened_null_is_the_whitener_of_the_gained_patch_operator():
    """The null of a seed is the raw clutter basis with the screen applied to its rows and
    columns: the projector whiten2d.build_whitener builds from the gained operator."""
    cfg = small()
    geo = border_seed.geometry(cfg)
    lam, z, na = acoustics(cfg)
    screen = sample_screen(1, 32, 32, 0.3, np.random.default_rng(5))
    W = border_seed.screened_whitener(geo, screen.gain_tx[0], screen.gain_rx[0])
    op = operator_for(cfg, geo["aperture"], lam, z).with_gains(screen.gain_tx[0], screen.gain_rx[0])
    ref = whiten2d.build_whitener(op, Q_(0.18, "cycle_per_mm"), k_max(lam, na))
    assert W.n_clutter_modes == ref.n_clutter_modes == 37 and W.null_cost_db == pytest.approx(ref.null_cost_db)
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(32, 32)) + 1j * rng.normal(size=(32, 32))
    assert np.linalg.norm(W.apply(Y) - ref.apply(Y)) < 1e-10 * np.linalg.norm(Y)


def test_a_cell_summary_pools_the_draws_of_every_screen():
    cfg = small(length_mm=5.0)
    records = [border_seed.run_seed(cfg, s)[0] for s in (0, 1)]
    s = border_seed.summarise(records)
    err = np.concatenate([r["errors_um"] for r in records])
    assert s["n_draws"] == 40 and s["n_seeds"] == 2
    assert s["rms_error_um"] == pytest.approx(np.sqrt(np.mean(err**2)))
    assert s["rms_error_ci95"][0] < s["rms_error_um"] < s["rms_error_ci95"][1]
    assert 0.6 < s["rms_over_crb"] < 1.5                               # 40 draws: at its bound within 3 sd
    assert s["C_e"] == pytest.approx(s["rms_error_um"] * 10 ** (48.3 / 20) * np.sqrt(5000.0 / s["w_um"]) / s["w_um"])
    assert border_seed.summarise(records) == s                         # the bootstrap is seeded


def _cell(length, rms, crb=None, snr="per_cell", phase="unknown", null="modelled", transition=50, ci=None, n=1000):
    crb = rms if crb is None else crb
    rng = np.random.default_rng(int(length * 10))
    err = rng.normal(size=(20, n // 20))
    err *= rms / np.sqrt(np.mean(err**2))                              # 20 screens whose pooled RMS is exactly rms
    return {"axes": {"border.length_mm": length, "border.snr": snr, "border.phase": phase,
                     "border.clutter_null": null, "border.transition_um": transition},
            "hash": "x", "rms_error_um": rms, "rms_error_ci95": ci or [0.95 * rms, 1.05 * rms], "crb_rms_um": crb,
            "rms_over_crb": rms / crb, "w_um": 1323.0, "C_e": 0.5, "n_draws": n, "errors_by_seed": err.tolist()}


LENGTHS = [2.5, 3.5, 5, 7, 10, 14, 20]


def test_the_claim_agrees_only_if_the_exponent_and_the_quoted_figure_both_hold():
    cfg = {"supports": ["C4-boundary-precision"], "noise": {"rho_agg_db": 48.3}}
    # (b) and (c) hold: sigma = 0.32 um at 10 mm, falling as L**-0.5
    good = [_cell(L, 0.32 * (L / 10.0) ** -0.5) for L in LENGTHS]
    out = judge_border(good, cfg)
    assert out["reference_group"]["exponent"] == pytest.approx(-0.5, abs=1e-9)
    lo, hi = out["reference_group"]["exponent_ci95"]
    assert lo < -0.5 < hi and hi - lo < 0.1
    claim = out["claims"]["C4-boundary-precision"]
    assert claim["agrees"] and claim["quoted"] == 0.32 and claim["measured"] == pytest.approx(0.32)
    assert out["exponent_holds"] and out["quoted_in_interval"] and out["attained"] and out["supports"] == ["C4-boundary-precision"]
    # (b) fails: the right number at 10 mm but an exponent of -0.37
    shallow = judge_border([_cell(L, 0.32 * (L / 10.0) ** -0.37) for L in LENGTHS], cfg)
    assert not shallow["exponent_holds"] and shallow["quoted_in_interval"]
    assert not shallow["claims"]["C4-boundary-precision"]["agrees"] and shallow["refutes"] == ["C4-boundary-precision"]
    # (c) fails: the right exponent, three times the quoted figure
    off = judge_border([_cell(L, 0.96 * (L / 10.0) ** -0.5) for L in LENGTHS], cfg)
    assert off["exponent_holds"] and not off["quoted_in_interval"]
    assert not off["claims"]["C4-boundary-precision"]["agrees"] and off["refutes"] == ["C4-boundary-precision"]
    # (a) is the run's pass condition, not the claim's: a cell 20 % over its bound fails the run
    over = judge_border([_cell(L, 0.32 * (L / 10.0) ** -0.5, crb=0.32 * (L / 10.0) ** -0.5 / 1.2) for L in LENGTHS], cfg)
    assert not over["attained"] and over["attainment"]["worst"] == pytest.approx(1.2)


def test_no_claim_is_judged_without_the_reference_cells_or_off_the_operating_snr():
    cfg = {"supports": ["C4-boundary-precision"], "noise": {"rho_agg_db": 48.3}}
    cells = [_cell(L, 0.32 * (L / 10.0) ** -0.5) for L in LENGTHS]
    assert judge_border(cells[:-1], cfg)["claims"] == {}                           # six lengths
    assert judge_border(cells, {**cfg, "noise": {"rho_agg_db": 60.0}})["claims"] == {}
    assert judge_border(cells, {**cfg, "supports": []})["claims"] == {}            # a config that does not list it
    total = [_cell(L, 0.9, snr="total") for L in LENGTHS]                          # the other reading judges nothing
    out = judge_border(total, cfg)
    assert out["claims"] == {} and out["groups"][0]["exponent"] == pytest.approx(0.0, abs=1e-9)


def test_the_body_runs_a_small_sweep_and_reports_every_group(tmp_path):
    cfg = small()
    cfg["sweep"] = {"border.length_mm": [2.5, 5], "border.snr": ["per_cell", "total"]}
    out = e26_border_precision(copy.deepcopy(cfg), tmp_path, None)
    assert len(out["cells"]) == 4 and len(out["groups"]) == 2
    assert all("errors_by_seed" not in c for c in out["cells"])                    # the draws stay in the cell files
    assert out["claims"] == {} and out["supports"] == [] and out["refutes"] == []  # two lengths judge nothing
    per_cell = next(g for g in out["groups"] if g["axes"]["border.snr"] == "per_cell")
    assert per_cell["lengths_mm"] == [2.5, 5] and len(per_cell["rms_error_um"]) == 2
    assert per_cell["crb_rms_um"][1] < per_cell["crb_rms_um"][0]                   # a longer border has the finer bound
    assert isinstance(out["passed"], bool) and out["attainment"]["n_cells"] == 4
