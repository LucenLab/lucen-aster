"""Experiment-body rules that do not need a sweep to check: which claims a run may judge,
how residue re-detection is counted, what E5 refuses, and how ``sweep:`` is inherited."""

from pathlib import Path

import pytest

from experiments.library import _listed, _residue_stats, e5_algorithm_variants
from experiments.registry import resolve_config
from experiments.sweep import cells_of

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"


def _record(n_false=0, n_peeled=6, ell=6, stop="gate", verdicts=()):
    return {"n_false_features": n_false, "n_peeled": n_peeled, "ell_realised": ell, "stop_reason": stop,
            "guard_verdicts": [{"accept": a, "reason": r, "llr": 1.0, "penalty": 15.6} for a, r in verdicts]}


def test_a_run_judges_only_the_claims_its_config_lists():
    claims = {"C3-octave-rate": {"agrees": False}, "S4-refit-gain": {"agrees": True}}
    assert _listed(claims, {"supports": ["S4-refit-gain"]}) == {"S4-refit-gain": {"agrees": True}}
    assert _listed(claims, {"supports": []}) == {} and _listed(claims, {}) == {}


def test_residue_redetection_counts_accepted_ghosts_and_guard_rejections():
    """The suppress policy never stops on a residue rule: six accepted ghosts end at ell_max,
    and a rejected candidate is masked. Both must count; a clean ladder must not."""
    clean = _record()
    ghosts = _record(n_false=6, n_peeled=12, stop="ell_max")
    rejected = _record(stop="guard: 5 consecutive rejections", verdicts=[(True, "isolated"), (False, "residue")])
    split = _record(verdicts=[(False, "split"), (True, "second source")])
    stopped = _record(n_peeled=3, ell=3, stop="residue: candidate within 3w of an accepted feature (split guard off)")
    s = _residue_stats([clean, ghosts, rejected, split, stopped])
    assert s["residue_redetection_rate"] == pytest.approx(3 / 5)
    assert s["false_features_per_seed"] == pytest.approx(6 / 5)
    assert s["excess_peels_per_seed"] == pytest.approx(6 / 5)
    assert s["guard_residue_rejections_per_seed"] == pytest.approx(1 / 5)
    assert _residue_stats([clean])["residue_redetection_rate"] == 0.0


def test_e5_refuses_a_base_refit_flag_under_a_variant_sweep(tmp_path):
    """peel_config ORs estimator.refit with variant == "refit": with the flag on, the greedy
    cells run the refit too (E5_schur 9fa299c355f1 did)."""
    cfg = resolve_config(EXP / "E5_schur.yaml")
    assert not cfg["estimator"].get("refit", False)
    cfg["estimator"]["refit"] = True
    with pytest.raises(ValueError, match="estimator.refit must be false"):
        e5_algorithm_variants(cfg, tmp_path, None)


@pytest.mark.parametrize("name", ["E5_algorithm_variants", "E5_helmet_deep", "E5_mixed", "E5_schur"])
def test_no_e5_config_sets_the_base_refit_flag(name):
    assert not resolve_config(EXP / f"{name}.yaml")["estimator"].get("refit", False)


def test_a_child_sweep_replaces_the_parent_sweep():
    """E2_harmonic names its own axes and inherits none of E2_calibration's: 2 arms x 3
    frequencies x 3 jitters x 2 remedies x 2 drifts at the 600 s it sets, with no
    integration-time axis and no no-pilot or leak-only arm from the parent (the first version
    of the child was 216 cells for an intended 12)."""
    cfg = resolve_config(EXP / "E2_harmonic.yaml")
    assert set(cfg["sweep"]) == {"calibration.arm", "clutter.harmonic_hz", "calibration.arfi.jitter",
                                 "calibration.harmonic_remedy", "skull.drift_rms"}
    cells = cells_of(cfg)
    assert len(cells) == 72
    assert all(cc["noise"]["integration_s"] == 600 and cc["calibration"]["arm"] in ("pilot", "pilot_leak") for _, cc in cells)
    # the parent keeps its own sweep, and a child without one inherits it whole
    assert len(cells_of(resolve_config(EXP / "E2_calibration.yaml"))) == 72
    assert len(cells_of(resolve_config(EXP / "E3_leak.yaml"))) == 33
    assert len(cells_of(resolve_config(EXP / "E3_smoke.yaml"))) == 5
