"""E21 and E24: the per-seed body, the threshold arithmetic, and both bodies on a miniature sweep."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import bodies_mismatch as bm
from experiments import ladder, mismatch_seed
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
SEED = 1003


def _cfg(n_levels=3, **mismatch) -> dict:
    cfg = resolve_config(ROOT / "configs" / "patch_2mhz_na030.yaml")
    cfg["array"]["n_elements"] = 32
    cfg["scene"].update({"kinds": ["centroid"], "n_levels": n_levels, "gamma": 0.5})
    cfg["estimator"].update({"variant": "refit", "split_guard": True, "on_reject": "suppress",
                             "null": mismatch.pop("null", "model")})
    cfg["mismatch"] = {"family": "none", "size": 0.0, **mismatch}
    return cfg


# -- the size ladder -----------------------------------------------------------------------

def test_error_size_is_given_or_read_off_the_step_ladder():
    cfg = _cfg(family="gain", size=3e-3)
    assert mismatch_seed.error_size(cfg) == 3e-3
    cfg["mismatch"].update({"step": 0, "steps": 8, "span": 300.0, "centre": 1e-2})
    assert mismatch_seed.error_size(cfg) == pytest.approx(1e-2 / np.sqrt(300.0))
    cfg["mismatch"]["step"] = 7
    assert mismatch_seed.error_size(cfg) == pytest.approx(1e-2 * np.sqrt(300.0))
    sizes = [mismatch_seed.error_size({**cfg, "mismatch": {**cfg["mismatch"], "step": s}}) for s in range(8)]
    assert np.allclose(np.diff(np.log(sizes)), np.log(300.0) / 7)                 # log-spaced
    cfg["mismatch"].update({"step": 3, "steps": 7, "span": 100.0, "centre": {"gain": {"model": {"8": 2.0, "0.008": 5.0}, "truth": 7.0}}})
    assert mismatch_seed.error_size(cfg) == pytest.approx(2.0)                    # the middle step is the centre
    cfg["clutter"]["amplitude_nm"] = 0.008
    assert mismatch_seed.error_size(cfg) == pytest.approx(5.0)
    cfg["estimator"]["null"] = "truth"
    assert mismatch_seed.error_size(cfg) == pytest.approx(7.0)
    assert mismatch_seed.resolved(cfg)["mismatch"]["size"] == pytest.approx(7.0) and "size" in cfg["mismatch"]


# -- scoring ----------------------------------------------------------------------------------

def test_a_rigid_offset_is_false_features_strictly_and_none_once_registered():
    truth = np.array([-12000.0, -3000.0, 4000.0, 15000.0])
    s = mismatch_seed.score_positions(truth, truth[[1, 0, 3, 2]] + 150.0, 1084.0)
    assert s["n_false_features"] == 4 and s["ell_realised"] == 0
    assert s["n_false_registered"] == 0 and s["ell_registered"] == 4 and s["registered_offset_um"] == pytest.approx(150.0)
    s = mismatch_seed.score_positions(truth, np.array([-12003.0, 4002.0, 9000.0]), 1084.0)
    assert s["n_false_features"] == 1 == s["n_false_registered"] and s["ell_realised"] == 2
    s = mismatch_seed.score_positions(truth, np.array([]), 1084.0)
    assert s["n_false_features"] == 0 and s["ell_realised"] == 0 and s["registered_offset_um"] == 0.0


def test_without_mismatch_the_seed_is_the_ladder_seed():
    cfg = _cfg()
    plain = {k: v for k, v in cfg.items() if k != "mismatch"}
    plain["estimator"] = {k: v for k, v in cfg["estimator"].items() if k != "null"}
    ref, _ = ladder.run_seed(plain, SEED)
    rec, raw = mismatch_seed.run_seed(cfg, SEED)
    assert rec["sha256_Y"] == ref["sha256_Y"] and rec["peel_x_um"] == ref["peel_x_um"]
    assert rec["ell_realised"] == ref["ell_realised"] == 3 and rec["n_false_features"] == 0 == rec["n_false_registered"]
    assert rec["eps_r"] < 1e-9 and abs(rec["level0_shift_um"]) < 1e-6 and rec["model_residue"] < 1e-13
    assert rec["level0_found"] and abs(rec["level0_error_um"]) < 5 * rec["level0_std_um"]
    json.dumps(rec)                                                               # a record is JSON
    assert set(raw) == {"truth_x_um", "peel_x_um"}


def test_summarise_reports_the_bias_against_the_noise_free_shift():
    def rec(err, shift, found=True, false=0):
        return {"ell_realised": 3, "ell_registered": 3, "n_levels": 3, "family": "gain", "size": 1e-2, "null": "truth",
                "calibrate": "none", "n_false_features": false, "n_false_registered": 0, "registered_offset_um": 0.0,
                "level0_found": found, "level0_error_um": err if found else None, "level0_std_um": 2.0 if found else None,
                "level0_shift_um": shift, "level0_crb_um": 2.0, "eps_r": 1e-2, "eps_r_worst": 2e-2, "model_residue": 1.4e-2,
                "residue_peak_db": 9.0, "template_peak_db": -3.0, "clutter_leak_snr_db": float("-inf"),
                "measured_rho_agg_db": 48.3, "stop_reason": "gate"}
    s = mismatch_seed.summarise([rec(3.0, 2.0), rec(5.0, 4.0, false=2), rec(-1.0, -3.0), rec(0.0, 9.0, found=False)])
    assert s["n_seeds"] == 4 and s["level0_found"] == 0.75 and s["false_features_per_seed"] == 0.5
    assert s["level0_bias_um"] == pytest.approx(7.0 / 3) and s["level0_bias_over_crb"] == pytest.approx(7.0 / 6)
    assert s["bias_minus_shift_um"] == pytest.approx(4.0 / 3)                     # (1 + 1 + 2) / 3
    assert s["bias_minus_shift_se_um"] == pytest.approx(np.std([1.0, 1.0, 2.0], ddof=1) / np.sqrt(3))
    assert s["level0_abs_shift_over_crb"] == pytest.approx((2 + 4 + 3 + 9) / 4 / 2.0)
    assert np.isnan(s["clutter_leak_snr_db"])


# -- thresholds -------------------------------------------------------------------------------

def test_crossing_interpolates_in_log_size_and_says_when_it_cannot():
    x = [1e-4, 1e-3, 1e-2, 1e-1]
    c = bm.crossing(x, [0.0, 0.0, 1.0, 4.0], 0.5)
    assert c["status"] == "bracketed" and c["value"] == pytest.approx(10 ** -2.5)
    assert bm.crossing(x, [0.9, 2.0, 3.0, 4.0], 0.5) == {"status": "below the range", "value": 1e-4}
    assert bm.crossing(x, [0.0, 0.1, 0.2, 0.3], 0.5) == {"status": "above the range", "value": 1e-1}
    down = bm.crossing(x, [6.0, 6.0, 4.0, 1.0], 5.0, rising=False)
    assert down["status"] == "bracketed" and down["value"] == pytest.approx(10 ** -2.5)
    assert bm.crossing(x, [0.0, 1.0, 0.2, 3.0], 0.5)["value"] == pytest.approx(10 ** -3.5)   # the FIRST crossing
    assert bm.crossing(x, [0.0, float("nan"), 1.0, 2.0], 0.5)["status"] == "bracketed"       # a hole is skipped
    assert bm.interpolate(x, [1e-3, 1e-2, 1e-1, 1.0], 10 ** -2.5) == pytest.approx(10 ** -1.5)


def _cell(family, null, rho, clutter, size, false, eps_r, **more):
    base = {"axes": {}, "family": family, "null": null, "rho_agg_db": rho, "clutter_nm": clutter, "calibrate": "none",
            "size": size, "false_features_per_seed": false, "false_registered_per_seed": false, "eps_r": eps_r,
            "model_residue": eps_r, "ell_realised_mean": 6.0, "ell_registered_mean": 6.0, "level0_found": 1.0,
            "bias_minus_shift_um": 0.1, "bias_minus_shift_se_um": 0.2, "level0_abs_shift_over_crb": 30 * eps_r,
            "level0_bias_over_crb": 0.0, "n_seeds": 16, "template_peak_db": 0.0, "clutter_leak_snr_db": 0.0,
            "residue_peak_db": 0.0}
    return {**base, **more}


def _synthetic(truth_at=8.0 / 260, ratio=4000.0, bias=0.1):
    """Cells whose false features jump from 0 to 2 where eps_r = size passes ``truth_at`` (truth)
    and truth_at / ratio (model) at 8 nm, and truth_at / 2 for the model null at 0.008 nm."""
    cells = []
    for null, clutter, at in (("truth", 8.0, truth_at), ("model", 8.0, truth_at / ratio),
                              ("truth", 0.008, truth_at), ("model", 0.008, truth_at / 2)):
        for size in at * 300.0 ** ((np.arange(8) - 3.5) / 7):
            cells.append(_cell("gain", null, 48.3, clutter, float(size), 2.0 if size > at else 0.0, float(size),
                               bias_minus_shift_um=bias))
    return cells


def test_e21_predictions_hold_on_cells_built_to_satisfy_them_and_fail_on_cells_built_not_to():
    good = bm.judge_e21(_synthetic())
    assert [p["status"] for p in good.values()] == ["holds", "holds", "holds"]
    row = good["false_features_start_under_truth"]["rows"][0]
    assert row["eps_r_times_rho0"] == pytest.approx(8.0, rel=0.25) and row["predicted"] == [5.0, 12.5]
    by_clutter = {r["clutter_nm"]: r for r in good["truth_over_model"]["rows"]}
    assert by_clutter[8.0]["ratio"] == pytest.approx(4000.0, rel=0.3) and by_clutter[0.008]["ratio"] == pytest.approx(2.0)
    assert by_clutter[8.0]["predicted"] == pytest.approx([2542 * 0.9 / 0.64, 2542 * 0.9 / 0.43])
    late = bm.judge_e21(_synthetic(truth_at=40.0 / 260))                          # the residue is found late
    assert late["false_features_start_under_truth"]["status"] == "fails"
    close = bm.judge_e21(_synthetic(ratio=50.0))                                  # the nulls are not that far apart
    assert close["truth_over_model"]["status"] == "fails"
    biased = bm.judge_e21(_synthetic(bias=1.0))                                   # 5 standard errors in every cell
    assert biased["bias_is_the_noise_free_shift"]["status"] == "fails"
    assert bm.judge_e21([c for c in _synthetic() if c["null"] != "model"])["truth_over_model"]["status"] == "not determined"


# -- the bodies, in miniature -------------------------------------------------------------------

def _run(body, cfg, tmp_path):
    cfg["_workers"] = 1
    return body(cfg, tmp_path, np.random.default_rng(0))


def test_e21_runs_a_miniature_sweep_and_judges_no_claim(tmp_path):
    cfg = _cfg(family="gain", step=0, steps=2, span=100.0, centre={"gain": {"model": 3e-4, "truth": 3e-2}})
    cfg.update({"name": "E21_test", "experiment": "E21", "supports": [], "run": {"seeds": 2, "seed_base": 1000}})
    cfg["sweep"] = {"mismatch.step": [0, 1], "estimator.null": ["model", "truth"]}
    m = _run(bm.BODIES["E21"], cfg, tmp_path)
    assert m["supports"] == [] and m["refutes"] == [] and m["claims"] == {} and len(m["cells"]) == 4
    assert set(m["predictions"]) == {"false_features_start_under_truth", "truth_over_model", "bias_is_the_noise_free_shift"}
    assert all(p["status"] in ("holds", "fails", "not determined") for p in m["predictions"].values())
    assert m["passed"] == all(p["status"] == "holds" for p in m["predictions"].values())
    by = {(c["null"], round(c["size"], 9)): c for c in m["cells"]}
    assert by[("truth", 3e-1)]["clutter_leak_snr_db"] != by[("truth", 3e-1)]["clutter_leak_snr_db"]   # nan: nothing leaks
    assert by[("model", 3e-3)]["clutter_leak_snr_db"] > by[("model", 3e-5)]["clutter_leak_snr_db"] + 30
    json.dumps(m)


def test_e24_runs_a_miniature_sweep_and_writes_its_table(tmp_path):
    cfg = _cfg(family="sound_speed", step=0, steps=3, span=100.0, calibrate="none",
               centre={"sound_speed": 5e-3, "position_axial": 107.0})
    cfg.update({"name": "E24_test", "experiment": "E24", "supports": [], "run": {"seeds": 2, "seed_base": 1000}})
    cfg["e24"] = {"channel": None}                                    # the estimates are the centres of the ladders
    cfg["sweep"] = {"mismatch.family": ["sound_speed", "position_axial"], "mismatch.step": [0, 1, 2],
                    "mismatch.calibrate": ["none", "pilot"], "estimator.null": ["truth"]}
    m = _run(bm.BODIES["E24"], cfg, tmp_path)
    assert m["supports"] == [] and len(m["cells"]) == 12 and {r["property"] for r in m["rows"]} == {"sound_speed", "position_axial"}
    row = next(r for r in m["rows"] if r["property"] == "position_axial" and r["calibrate"] == "pilot")
    assert set(row) >= {"one_level", "false_0p1", "false_0p1_registered", "one_crb", "eps_r_3p8e-2", "estimate"}
    assert row["estimate"] == 107.0 and bm.estimates_e24({"e24": {"estimates": {"a": 1.0}}}) == {"a": 1.0}
    text = bm.tolerances_markdown(m)
    assert text.startswith("# Hardware tolerances") and "sound speed" in text and "| property |" in text
    assert "15.6 ps" in text and "pending" in text.lower()                       # timing jitter and drift are listed, not simulated
    assert (tmp_path / "tolerances.md").read_text(encoding="utf-8") == text
