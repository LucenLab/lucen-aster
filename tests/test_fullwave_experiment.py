"""E13 (experiments/fullwave_seed.py): geometry taken from the harness, the per-seed body, the
crossing and aberration measures, and the experiment end to end on a grid small enough for a
test (0.5 MHz on a 400 um lattice: the same 7.7 points per wavelength, sixteen elements)."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import fullwave_seed as fs
from experiments.forward_data import acoustics, build_aperture
from experiments.library import EXPERIMENTS
from experiments.registry import resolve_config
from experiments.sweep import cells_of

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "E13_fullwave_screen.yaml"


def tiny() -> dict:
    cfg = resolve_config(CONFIG)
    cfg["acoustics"]["frequency_mhz"] = 0.5
    cfg["array"]["n_elements"] = 16
    fw = cfg["fullwave"]
    fw.update({"dx_um": 400, "roi_point_um": 400, "pml_mm": 8.0, "patch_mm": [2, 6, 20, 60],
               "margin_mm": {"lateral": 5.0, "behind_array": 2.4, "beyond_focus": 2.4}})
    fw["skull"]["roughness_rms_um"] = 200.0
    fw["checks"] = {"tolerance": 0.10,
                    "refine": {"gates": True, "seeds": 1, "case": {"fullwave.skull.kind": "layered"}, "override": {"fullwave.refine": 2}},
                    "pml": {"gates": True, "seeds": 1, "case": {"fullwave.skull.kind": "layered"}, "override": {"fullwave.pml_mm": 12.0}},
                    "lattice": {"gates": False, "seeds": 1, "case": {"fullwave.skull.kind": "smooth"},
                                "override": {"fullwave.dx_um": 200}}}
    cfg["sweep"] = {"fullwave.skull.kind": ["layered", "slab"]}
    cfg["run"].update({"seeds": 2, "seed_base": 0, "n_workers": 1, "save_raw_matrices": False})
    return cfg


def with_kind(cfg: dict, kind: str) -> dict:
    cc = copy.deepcopy({k: v for k, v in cfg.items() if k != "sweep"})
    cc["fullwave"]["skull"]["kind"] = kind
    return cc


def test_the_config_sweeps_three_thicknesses_and_the_slab_control_and_judges_nothing():
    cfg = resolve_config(CONFIG)
    assert cfg["experiment"] == "E13" and EXPERIMENTS["E13"] is fs.e13_fullwave_screen
    assert cfg["supports"] == []
    cells = [c for c, _ in cells_of(cfg)]
    assert len(cells) == 9
    assert {c["fullwave.skull.kind"] for c in cells} == {"layered", "smooth", "slab"}
    assert {c["fullwave.skull.thickness_mm"] for c in cells} == {2.5, 4.0, 6.5}
    assert min(cfg["fullwave"]["patch_mm"]) <= 0.5 and max(cfg["fullwave"]["patch_mm"]) == 60
    checks = cfg["fullwave"]["checks"]
    assert checks["tolerance"] == 0.10
    assert {k for k, v in checks.items() if k != "tolerance" and v["gates"]} == {"refine", "pml"}      # the solver checks
    assert "fullwave" not in resolve_config(ROOT / "configs" / "base.yaml")          # nothing added to base.yaml


def test_geometry_is_the_operating_point_of_the_harness():
    """The elements are the harness's own (same layout seed), the ROI points sit on nodes at the
    focal depth, and the lattice is 70 x 45 mm at 100 um."""
    cfg = resolve_config(CONFIG)
    g = fs.geometry(cfg)
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    assert np.array_equal(g.element_x_um, ap.positions.to("um").magnitude[:, 0])
    assert g.elements.to("um").magnitude.shape == (128, 2) and np.all(g.elements.magnitude[:, 1] == 0.0)
    assert g.roi_x_um.size == 600 and g.roi_x_um[0] == -29950.0 and g.roi_x_um[-1] == 29950.0
    assert np.all(g.roi.to("um").magnitude[:, 1] == 40000.0)
    assert (g.x_um.size, g.z_um.size, g.h_um) == (700, 451, 100.0)
    assert (g.x_um[0], g.x_um[-1], g.z_um[0], g.z_um[-1]) == (-34950.0, 34950.0, -2500.0, 42500.0)
    assert np.isin(g.roi_x_um, g.x_um).all() and 0.0 in g.z_um and 40000.0 in g.z_um
    assert g.frequency.to("MHz").magnitude == 2.0
    bad = copy.deepcopy(cfg)
    bad["fullwave"]["margin_mm"]["behind_array"] = 2.53
    with pytest.raises(ValueError, match="must fall on nodes"):
        fs.geometry(bad)


def test_crossing_interpolates_in_log_log_and_says_when_it_cannot():
    size = [0.5, 1.0, 2.0, 4.0, 8.0]
    eps = [1e-3 * s**1.5 for s in size]                                       # a power law: exact in log-log
    value, status = fs.crossing(size, eps, 2e-2)
    assert status == "crossed" and value == pytest.approx(20.0 ** (1 / 1.5), rel=1e-12)
    assert fs.crossing(size, eps, 1e-4) == (0.5, "below_range")               # already above at the smallest patch
    value, status = fs.crossing(size, eps, 1.0)
    assert status == "never" and np.isnan(value)
    assert fs.crossing(size[::-1], eps[::-1], 2e-2)[0] == pytest.approx(20.0 ** (1 / 1.5))      # order does not matter


def test_aberration_reads_the_rms_and_correlation_length_of_a_delay_profile():
    x = np.sort(np.random.default_rng(0).uniform(-12600.0, 12600.0, 128))
    period, amp_ns, f = 6000.0, 40.0, 2.0e6
    delay_ns = 300.0 + 0.004 * x + 2e-7 * x**2 + amp_ns * np.cos(2 * np.pi * x / period)       # plate terms + a ripple
    gains = 0.3 * np.exp(-2j * np.pi * f * delay_ns * 1e-9)
    rms, fwhm = fs.aberration(gains, x, f)
    assert rms == pytest.approx(amp_ns / np.sqrt(2), rel=0.1)
    assert fwhm == pytest.approx(period / 3 / 1000.0, rel=0.1)                # a cosine's autocorrelation is 1/2 at period / 6
    assert fs.aberration(np.ones(128, dtype=complex), x, f)[0] == pytest.approx(0.0, abs=1e-9)


def test_patch_curves_find_no_error_where_a_patch_has_one_screen():
    rng = np.random.default_rng(1)
    roi_x = -30000.0 + (np.arange(60) + 0.5) * 1000.0                         # 60 points over 60 mm
    ref = rng.normal(size=(12, 60)) + 1j * rng.normal(size=(12, 60))
    g = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(3, 12)))                  # one screen per 20 mm
    true = g[np.repeat(np.arange(3), 20)].T * ref
    curves, per_point = fs.patch_curves(true, ref, roi_x, [5, 10, 20, 30, 60], 60.0)
    assert curves["patch_mm"] == [5.0, 10.0, 20.0, 30.0, 60.0] and curves["points_per_patch"] == [5, 10, 20, 30, 60]
    assert max(curves["eps_tiled"][:3]) < 1e-12 and min(curves["eps_tiled"][3:]) > 0.1
    assert max(curves["eps_centred"][:3]) < 1e-12 and curves["eps_centred"][4] == pytest.approx(curves["eps_tiled"][4])
    assert per_point.shape == (5, 60)
    assert curves["eps_tiled_inner"][3] == pytest.approx(np.mean(per_point[3][np.abs(roi_x) < 10000.0]))


def test_no_skull_leaves_no_error_and_a_skull_leaves_one_that_grows_with_the_patch():
    cfg = tiny()
    rec, raw = fs.run_seed(with_kind(cfg, "none"), 0)
    assert max(rec["eps_tiled"]) < 1e-14 and max(rec["eps_centred"]) < 1e-14  # the same matrix twice: roundoff of the fit
    assert rec["insertion_loss_db"] == 0.0 and rec["crossing"]["eps_tiled"]["status"] == ["never", "never"]
    assert set(rec["crossing"]) == set(fs.CROSSED) and all(name in rec for name in fs.CURVES)
    assert "interfaces_um" not in raw
    rec, raw = fs.run_seed(with_kind(cfg, "layered"), 0)
    assert rec["patch_mm"] == [2.0, 6.0, 20.0, 60.0] and rec["points_per_patch"] == [5, 15, 50, 150]
    assert np.all(np.diff(rec["eps_tiled"]) > 0) and 0.0 < rec["eps_tiled"][0] < rec["eps_tiled"][-1]
    for a, b, c in zip(rec["eps_tiled_registered"], rec["eps_tiled_scaled"], rec["eps_tiled"]):
        assert a <= b * (1 + 1e-9) <= c * (1 + 1e-9)                          # each fit is allowed more than the last
    assert rec["insertion_loss_db"] > 1.0 and rec["n_elements"] == 16 and rec["n_roi_points"] == 150
    assert raw["eps_point"].shape == (4, 150) and raw["interfaces_um"].shape[0] == 4 and raw["screen_1mm"].shape == (16,)


def test_the_smooth_skull_is_the_layered_one_without_its_roughness():
    cfg = tiny()
    geom = fs.geometry(with_kind(cfg, "smooth"))
    smooth = fs.medium(with_kind(cfg, "smooth"), geom, 5)
    no_rough = with_kind(cfg, "layered")
    no_rough["fullwave"]["skull"]["roughness_rms_um"] = 0.0
    rough = fs.medium(with_kind(cfg, "layered"), geom, 5)
    assert np.array_equal(smooth.c.magnitude, fs.medium(no_rough, geom, 5).c.magnitude)
    assert not np.array_equal(smooth.c.magnitude, rough.c.magnitude)
    thickness = lambda m: m.interfaces.magnitude[3] - m.interfaces.magnitude[0]          # noqa: E731
    assert np.std(thickness(smooth)) < np.std(thickness(rough))                # the same thickness function, less the roughness
    with pytest.raises(ValueError, match="layered, smooth, slab or none"):
        fs.medium(with_kind(cfg, "rough"), geom, 5)


def test_a_seed_is_reproducible_and_the_slab_does_not_depend_on_it():
    cfg = tiny()
    a, raw_a = fs.run_seed(with_kind(cfg, "layered"), 3)
    b, raw_b = fs.run_seed(with_kind(cfg, "layered"), 3)
    c, _ = fs.run_seed(with_kind(cfg, "layered"), 4)

    def same(r, s, ignore=("seconds",)):                                      # wall time is not reproducible; nan == nan here
        return json.dumps({k: v for k, v in r.items() if k not in ignore}, sort_keys=True) ==             json.dumps({k: v for k, v in s.items() if k not in ignore}, sort_keys=True)

    assert same(a, b) and all(np.array_equal(raw_a[k], raw_b[k]) for k in raw_a)
    assert a["eps_tiled"] != c["eps_tiled"]
    s3, _ = fs.run_seed(with_kind(cfg, "slab"), 3)
    s4, _ = fs.run_seed(with_kind(cfg, "slab"), 4)
    assert same(s3, s4, ignore=("seconds", "seed"))


def test_summarise_gives_student_t_intervals_over_seeds():
    cfg = tiny()
    recs = [fs.run_seed(with_kind(cfg, "layered"), s)[0] for s in (0, 1, 2)]
    s = fs.summarise(recs)
    assert s["n_seeds"] == 3 and s["kind"] == "layered" and s["patch_mm"] == recs[0]["patch_mm"]
    v = np.array([r["eps_tiled"][1] for r in recs])
    half = 4.302652729911275 * v.std(ddof=1) / np.sqrt(3)                     # t(0.975, 2 degrees of freedom)
    assert s["eps_tiled"]["mean"][1] == pytest.approx(v.mean())
    assert s["eps_tiled"]["ci95"][1] == pytest.approx([v.mean() - half, v.mean() + half])
    assert s["eps_tiled"]["min"][1] == v.min() and s["eps_tiled"]["max"][1] == v.max()
    row = s["crossing"]["eps_tiled"][1]
    assert row["bar"] == 2.0e-2 and row["seeds_crossed"] + row["seeds_below_range"] + row["seeds_never"] == 3
    one = fs.summarise(recs[:1])
    assert np.all(np.isnan(one["eps_tiled"]["ci95"][0]))                      # no interval from one seed
    assert fs.summarise([]) == {"n_seeds": 0}


def test_the_experiment_runs_its_cells_and_both_checks(tmp_path):
    cfg = tiny()
    m = fs.e13_fullwave_screen(cfg, tmp_path, None)
    assert m["claims"] == {} and m["supports"] == [] and m["refutes"] == [] and not m["violation_allowed"]
    assert m["bars"] == [1.9e-3, 2.0e-2]
    assert [g["kind"] for g in m["groups"]] == ["layered", "slab"] and all(g["n_seeds"] == 2 for g in m["groups"])
    layered, slab = m["groups"]
    assert slab["eps_tiled"]["min"] == slab["eps_tiled"]["max"]               # the control has no realisation
    assert max(slab["eps_plate_tiled"]["max"]) < 1e-12 and min(slab["eps_tiled"]["mean"]) > 1e-4      # it is its own plate
    assert max(layered["eps_plate_tiled"]["mean"]) > 1e-3                     # a rough skull is not
    assert set(m["checks"]) == {"refine", "pml", "lattice"} and not m["checks"]["lattice"]["gates_pass"]
    refine, pml = m["checks"]["refine"], m["checks"]["pml"]
    assert refine["seeds"][0]["n_unknowns"][1] > 3.5 * refine["seeds"][0]["n_unknowns"][0]     # a grid twice as fine
    assert refine["tolerance"] == 0.10 and refine["passed"] == (refine["max_abs_change"] <= 0.10)
    assert pml["max_abs_change"] < 0.05                                       # a thicker PML changes nothing material
    assert m["passed"] == (refine["passed"] and pml["passed"])
    assert (tmp_path / "cells").is_dir() and len(list((tmp_path / "cells").iterdir())) == 2
