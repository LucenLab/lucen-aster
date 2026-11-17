"""gamma from a map (metrics/gamma.py) on synthetic fields of known gamma.

Every tolerance below was written before the first run (house rule 5) and comes from the
module docstring's predictions, not from what the estimator returned:

* TOL = 5 %: Gaussian random fields of spectral exponent beta = d + 2H must give 2**-H, in one
  and two dimensions, periodic and cropped (a crop is what a real map is).
* the same 5 % for an edge-dominated field's RMS ratio against 2**-1/2, 10 % for its local
  ratio against 1;
* 5 % for a ladder of harness scenes, level l rendered at size w / 2**l: the local ratio
  against scene.gamma, the RMS ratio against scene.gamma / sqrt 2;
* the stated 95 % interval must hold the truth in at least 16 of 20 seeds (1-D) and 9 of 12
  (2-D).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import fft as sfft

from asterism.forward.primitives import generate_scene
from asterism.metrics import gamma as G
from asterism.metrics.gamma import (FEATURE_WAVELENGTH, NotAPowerLaw, estimate_gamma,
                                    gamma_from_spectral_exponent, ladder_coverage, spectral_exponent)
from asterism.units import Q_, BareFloatError

ROOT = Path(__file__).resolve().parents[1]
UM = Q_(1.0, "um")
TOL = 0.05               # relative, on gamma
TOL_LOCAL_EDGES = 0.10   # relative, on the local ratio of an edge-dominated field
W = Q_(1084.0, "um")     # E1, patch point


# --- synthetic fields ---------------------------------------------------------------------------

def _radial_k(shape):
    k2 = 0.0
    for i, n in enumerate(shape):
        f = sfft.rfftfreq(n) if i == len(shape) - 1 else sfft.fftfreq(n)
        idx = [None] * len(shape)
        idx[i] = slice(None)
        k2 = k2 + f[tuple(idx)] ** 2
    return np.sqrt(k2)


def shaped_noise(shape, transfer, rng):
    """White Gaussian noise multiplied by ``transfer(|k|)`` in Fourier space (periodic field)."""
    k = _radial_k(shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(k > 0, transfer(np.where(k > 0, k, 1.0)), 0.0)
    f = sfft.irfftn(sfft.rfftn(rng.standard_normal(shape)) * t, s=shape)
    return f / f.std()


def grf(shape, hurst, rng):
    """Gaussian random field whose d-dimensional PSD is |k|**-(d + 2H): gamma = 2**-H."""
    d = len(shape)
    return shaped_noise(shape, lambda k: k ** (-(d + 2.0 * hurst) / 2.0), rng)


def telegraph(n, mean_run, rng):
    """Piecewise-constant profile: Poisson jump positions, independent N(0, 1) levels."""
    jumps = np.flatnonzero(rng.random(n) < 1.0 / mean_run)
    levels = rng.standard_normal(jumps.size + 1)
    return levels[np.searchsorted(jumps, np.arange(n), side="right")]


def cartoon(n, n_discs, r_lo, r_hi, rng):
    """Piecewise-constant map: discs of random radius and height, edges ramped over one pixel."""
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    f = np.zeros((n, n))
    for _ in range(n_discs):
        cx, cy = rng.uniform(0, n, size=2)
        r = rng.uniform(r_lo, r_hi)
        f += rng.standard_normal() * np.clip(r - np.hypot(xx - cx, yy - cy) + 0.5, 0.0, 1.0)
    return f


def ladder_profile(gamma, n_scenes, dx_um, seed, *, n_levels=8, integrated=False):
    """Harness scenes laid end to end and rendered as a displacement profile.

    Each scene is ``generate_scene`` on configs/base.yaml's scene block (centroids, the given
    gamma and depth, constant w = 1084 um). The harness gives a primitive a position, a level
    and a complex amplitude a0 * gamma**level but no size; the appendix's reading of a level is
    a feature of size w / 2**level, so each primitive is drawn as a Gaussian of that FWHM.
    ``integrated=False``: the amplitude is the bump's height (local amplitude ratio = gamma).
    ``integrated=True``: the amplitude is the bump's integral over the resolution cell, which
    is what the operator's centroid amplitude is (local amplitude ratio = 2 * gamma)."""
    cfg = {"scene": dict(yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))["scene"])}
    cfg["scene"].update(kinds=["centroid"], n_levels=n_levels, gamma=gamma, amplitude_model="ladder")
    roi_um = 1000.0 * float(cfg["scene"]["roi_mm"])
    x = -roi_um / 2 + dx_um * np.arange(int(round(roi_um / dx_um)))
    w_um = float(W.to("um").magnitude)
    parts = []
    for k in range(n_scenes):
        scene = generate_scene(cfg, W, np.random.default_rng(seed + k))
        f = np.zeros(x.size, dtype=complex)
        for pos, lv, amp in zip(scene.positions().to("um").magnitude, scene.levels(), scene.amplitudes()):
            fwhm = w_um / 2.0 ** lv
            sig = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            f += amp * (w_um / fwhm if integrated else 1.0) * np.exp(-0.5 * ((x - pos) / sig) ** 2)
        parts.append(f)
    return np.concatenate(parts), roi_um


def level_wavelength_um(level):
    """Band in which a level's Gaussian feature is strongest (1-D)."""
    return FEATURE_WAVELENGTH[1] * float(W.to("um").magnitude) / 2.0 ** level


# --- the relations in the docstring ---------------------------------------------------------------

def test_gamma_and_spectral_exponent_are_related_through_the_dimension():
    assert gamma_from_spectral_exponent(3.0, 1) == pytest.approx(0.5)
    assert gamma_from_spectral_exponent(4.0, 2) == pytest.approx(0.5)
    assert gamma_from_spectral_exponent(5.0, 3) == pytest.approx(0.5)
    assert spectral_exponent(0.125, 3) == pytest.approx(9.0)
    assert spectral_exponent(2.0 ** -1.5, 2) == pytest.approx(5.0)
    assert gamma_from_spectral_exponent(0.0, 2) == pytest.approx(2.0)          # white noise: 2**(d/2)
    for g in (0.125, 0.354, 0.5, 0.9):
        assert gamma_from_spectral_exponent(spectral_exponent(g, 2), 2) == pytest.approx(g)


def test_a_band_has_unit_gain_at_its_centre_and_a_quarter_one_octave_away():
    x = np.arange(16384)
    est = estimate_gamma(3.0 * np.sin(2 * np.pi * x / 64.0), UM, n_boot=10)
    c = dict(zip(est.wavelengths.to("um").magnitude.round(6).tolist(), est.contrast))
    assert c[64.0] == pytest.approx(3.0 / np.sqrt(2.0), rel=0.01)
    assert c[32.0] == pytest.approx(0.25 * 3.0 / np.sqrt(2.0), rel=0.02)
    assert c[128.0] == pytest.approx(0.25 * 3.0 / np.sqrt(2.0), rel=0.02)


@pytest.mark.parametrize("ndim", [1, 2])
def test_a_gaussian_feature_is_strongest_in_the_band_the_coverage_rule_assumes(ndim):
    lam = 128.0
    fwhm = lam / FEATURE_WAVELENGTH[ndim]
    sig = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    n = 4096 if ndim == 1 else 1024
    ax = np.arange(n) - n / 2
    r2 = ax**2 if ndim == 1 else ax[:, None] ** 2 + ax[None, :] ** 2
    bump = np.exp(-0.5 * r2 / sig**2)
    wl = 32.0 * 2.0 ** np.arange(4)                                            # 32 .. 256 pixels
    peak = [float(np.max(np.abs(d))) for d in G.band_details(bump, wl)]
    assert wl[int(np.argmax(peak))] == lam


def test_spacing_must_be_a_quantity_and_the_field_a_finite_profile_or_map():
    f = np.random.default_rng(0).standard_normal(4096)
    with pytest.raises(BareFloatError):
        estimate_gamma(f, 1.0)
    with pytest.raises(BareFloatError):
        estimate_gamma(f, UM, fit_range=(8.0, 64.0))
    with pytest.raises(ValueError):
        estimate_gamma(np.zeros((4, 4, 4)), UM)
    with pytest.raises(ValueError):
        estimate_gamma(np.where(np.arange(4096) == 7, np.nan, f), UM)
    with pytest.raises(ValueError):
        estimate_gamma(f, UM, min_wavelength=Q_(2.0, "um"))                    # below 4 pixels
    with pytest.raises(ValueError):
        estimate_gamma(f, UM, statistic="peak")


def test_same_seed_same_numbers():
    f = grf((16384,), 1.0, np.random.default_rng(3))
    a = estimate_gamma(f, UM, seed=11)
    b = estimate_gamma(f, UM, seed=11)
    assert a.gamma == b.gamma and a.ci95 == b.ci95
    assert np.array_equal(a.contrast, b.contrast) and np.array_equal(a.flatness, b.flatness)
    assert estimate_gamma(f, UM, seed=12).ci95 != a.ci95                       # the seed is the bootstrap's


# --- self-similar textures: Gaussian random fields of given spectral slope ------------------------

@pytest.mark.parametrize("hurst", [0.5, 1.0, 1.5, 3.0])
def test_1d_gaussian_field_recovers_gamma(hurst):
    truth = 2.0 ** -hurst
    est = estimate_gamma(grf((65536,), hurst, np.random.default_rng(100)), UM)
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(truth, rel=TOL)
    assert est.fits["local"].gamma == pytest.approx(truth, rel=TOL)
    assert abs(est.codimension) < 0.15                                         # a texture: local = rms
    assert spectral_exponent(est.gamma, 1) == pytest.approx(1 + 2 * hurst, abs=0.15)


@pytest.mark.parametrize("hurst", [0.5, 1.0, 1.5, 3.0])
def test_2d_gaussian_field_recovers_gamma(hurst):
    truth = 2.0 ** -hurst
    est = estimate_gamma(grf((1024, 1024), hurst, np.random.default_rng(200)), Q_(30.0, "um"))
    assert not est.refused, est.reason
    assert est.ndim == 2 and est.gamma == pytest.approx(truth, rel=TOL)
    assert est.fits["local"].gamma == pytest.approx(truth, rel=TOL)
    assert abs(est.codimension) < 0.15
    assert np.all(np.abs(est.flatness[est.fitted][:3] - 3.0) < 0.3)            # Gaussian: flatness 3
    assert est.fitted_range.to("um").magnitude.tolist() == pytest.approx([120.0, 3840.0])


@pytest.mark.parametrize("hurst", [1.0, 3.0])
def test_a_crop_recovers_gamma_as_a_periodic_field_does_1d(hurst):
    """A real map is a crop: no periodicity, and for a steep spectrum a border jump would leak
    into every band if the field were wrapped instead of reflected and its margins dropped."""
    big = grf((262144,), hurst, np.random.default_rng(300))
    est = estimate_gamma(big[100000:165536], UM)
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(2.0 ** -hurst, rel=TOL)


@pytest.mark.parametrize("hurst", [1.0, 3.0])
def test_a_crop_recovers_gamma_as_a_periodic_field_does_2d(hurst):
    big = grf((2048, 2048), hurst, np.random.default_rng(400))
    est = estimate_gamma(big[300:1324, 700:1724], UM)
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(2.0 ** -hurst, rel=TOL)


def test_a_profile_through_a_map_has_the_maps_gamma():
    """H belongs to the field, not to the dimension of the cut (beta_1 = beta_2 - 1)."""
    f = grf((256, 32768), 1.0, np.random.default_rng(500))                    # PSD |k|**-4 in two dimensions
    est = estimate_gamma(f[0], UM, fit_range=(Q_(4.0, "um"), Q_(256.0, "um")))
    assert not est.refused, est.reason
    assert est.ndim == 1 and est.gamma == pytest.approx(0.5, rel=TOL)


def test_the_stated_interval_holds_the_truth_1d():
    inside, refused, width = 0, 0, []
    for seed in range(20):
        est = estimate_gamma(grf((65536,), 1.0, np.random.default_rng(1000 + seed)), UM, seed=seed)
        refused += est.refused
        if not est.refused:
            inside += est.ci95[0] <= 0.5 <= est.ci95[1]
            width.append(est.ci95[1] - est.ci95[0])
    assert refused == 0
    assert inside >= 16, f"truth inside the 95 % interval in {inside} of 20 seeds (median width {np.median(width):.4f})"


def test_the_stated_interval_holds_the_truth_2d():
    inside, refused, width = 0, 0, []
    for seed in range(12):
        est = estimate_gamma(grf((512, 512), 1.0, np.random.default_rng(2000 + seed)), UM, seed=seed)
        refused += est.refused
        if not est.refused:
            inside += est.ci95[0] <= 0.5 <= est.ci95[1]
            width.append(est.ci95[1] - est.ci95[0])
    assert refused == 0
    assert inside >= 9, f"truth inside the 95 % interval in {inside} of 12 seeds (median width {np.median(width):.4f})"


# --- edge-dominated fields: the RMS ratio is 2**-1/2 whatever the jumps are ------------------------

def test_piecewise_constant_profile_reads_root_half_on_the_spectrum_and_one_locally():
    f = telegraph(1 << 20, 16384, np.random.default_rng(600))
    est = estimate_gamma(f, UM, fit_range=(Q_(16.0, "um"), Q_(1024.0, "um")))
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(2.0 ** -0.5, rel=TOL)
    local = est.fits["local"]
    assert not local.refused, local.reason
    assert local.gamma == pytest.approx(1.0, rel=TOL_LOCAL_EDGES)
    assert est.codimension == pytest.approx(1.0, abs=0.3)
    ratio = est.flatness[est.fitted][:-1] / est.flatness[est.fitted][1:]       # finer over coarser
    assert 1.8 < np.exp(np.mean(np.log(ratio))) < 2.2                          # doubles per octave finer
    assert np.all((ratio > 1.5) & (ratio < 2.5))


def test_piecewise_constant_map_reads_root_half_on_the_spectrum_and_one_locally():
    f = cartoon(1024, 12, 150.0, 400.0, np.random.default_rng(700))
    est = estimate_gamma(f, UM, fit_range=(Q_(8.0, "um"), Q_(64.0, "um")))
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(2.0 ** -0.5, rel=TOL)                    # S ~ k**-3 in two dimensions
    local = est.fits["local"]
    assert not local.refused, local.reason
    assert local.gamma == pytest.approx(1.0, rel=TOL_LOCAL_EDGES)
    assert est.codimension == pytest.approx(1.0, abs=0.3)


# --- ladders built the way the harness builds scenes ----------------------------------------------

LADDER_FIT = (Q_(level_wavelength_um(5), "um"), Q_(level_wavelength_um(2), "um"))   # levels 2..5 of 0..7
LADDER_KW = dict(fit_range=LADDER_FIT, min_wavelength=Q_(level_wavelength_um(8), "um"))


@pytest.mark.parametrize("gamma", [0.35, 0.5, 0.7])
def test_harness_ladder_local_ratio_is_scene_gamma_and_rms_is_gamma_over_root_two(gamma):
    """One feature per level in a profile: the spectrum (RMS) reads gamma / sqrt 2, because the
    features' share of the profile halves with every level; the local statistic reads gamma."""
    f, roi_um = ladder_profile(gamma, 16, 1.5, seed=800)
    est = estimate_gamma(f, Q_(1.5, "um"), statistic="local", block=Q_(roi_um, "um"), **LADDER_KW)
    assert est.n_blocks == 16 and int(est.fitted.sum()) == 4
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(gamma, rel=TOL)
    rms = est.fits["rms"]
    assert not rms.refused, rms.reason
    assert rms.gamma == pytest.approx(gamma / np.sqrt(2.0), rel=TOL)
    assert est.codimension == pytest.approx(1.0, abs=0.2)                      # d - D = 1 - 0


def test_harness_ladder_with_amplitude_as_the_operator_sees_it_reads_twice_scene_gamma():
    """scene.gamma is the ratio of what the operator sees (the feature's integral over the
    cell). Drawn that way, the map's local ratio is 2 * gamma in a profile and the RMS ratio
    sqrt 2 * gamma: a map's gamma and scene.gamma differ by 2**d for compact features."""
    f, roi_um = ladder_profile(0.35, 16, 1.5, seed=800, integrated=True)
    est = estimate_gamma(f, Q_(1.5, "um"), statistic="local", block=Q_(roi_um, "um"), **LADDER_KW)
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(0.70, rel=TOL)
    assert est.fits["rms"].gamma == pytest.approx(0.35 * np.sqrt(2.0), rel=TOL)


def test_harness_ladder_stated_interval_holds_scene_gamma():
    f, roi_um = ladder_profile(0.5, 16, 1.5, seed=800)
    est = estimate_gamma(f, Q_(1.5, "um"), statistic="local", block=Q_(roi_um, "um"), **LADDER_KW)
    assert not est.refused, est.reason
    assert est.ci95[0] <= 0.5 <= est.ci95[1], f"gamma {est.gamma:.4f}, interval {est.ci95}"


def test_harness_ladder_is_refused_beyond_its_own_levels():
    """Below the finest level and above the coarsest there is no ladder: over every measurable
    band the contrast is not a power law, and no number comes back."""
    f, roi_um = ladder_profile(0.5, 16, 1.5, seed=800)
    est = estimate_gamma(f, Q_(1.5, "um"), block=Q_(roi_um, "um"))
    assert est.refused and est.gamma is None and est.ci95 is None
    assert "not a power law" in est.reason


# --- refusals ---------------------------------------------------------------------------------------

def _assert_refused_as_not_a_power_law(est):
    assert est.refused and est.gamma is None and est.ci95 is None
    assert "not a power law" in est.reason and "dB" in est.reason and "fitted range: wavelengths" in est.reason
    assert est.fit.misfit_db > est.max_misfit_db and est.fit.misfit_z > G.MISFIT_Z
    with pytest.raises(NotAPowerLaw):
        est.scalar()
    assert "REFUSED" in est.report()


def test_refuses_a_field_with_a_single_correlation_length():
    f = shaped_noise((65536,), lambda k: np.exp(-0.5 * (2 * np.pi * k * 32.0) ** 2), np.random.default_rng(900))
    _assert_refused_as_not_a_power_law(estimate_gamma(f, UM))


def test_refuses_a_power_law_with_a_noise_floor():
    rng = np.random.default_rng(901)
    f = grf((65536,), 1.0, rng) + 1e-2 * rng.standard_normal(65536)
    _assert_refused_as_not_a_power_law(estimate_gamma(f, UM))


def test_refuses_a_map_smoothed_by_a_sliding_window():
    """The published maps are averages over a 0.5 mm disc sampled every 30 um (a 16.7-pixel
    window): the bands inside the window measure the window."""
    rng = np.random.default_rng(902)
    f = grf((512, 512), 0.5, rng)
    yy, xx = np.mgrid[0:512, 0:512]
    disc = (np.hypot(np.minimum(xx, 512 - xx), np.minimum(yy, 512 - yy)) <= 8.33).astype(float)
    smooth = sfft.irfftn(sfft.rfftn(f) * sfft.rfftn(disc / disc.sum()), s=f.shape)
    assert not estimate_gamma(f, Q_(30.0, "um")).refused
    _assert_refused_as_not_a_power_law(estimate_gamma(smooth, Q_(30.0, "um")))


def test_refuses_a_map_with_too_few_scales_and_says_how_many():
    est = estimate_gamma(grf((91, 91), 1.0, np.random.default_rng(903)), Q_(30.0, "um"))
    assert est.refused and est.gamma is None
    assert est.wavelengths.to("um").magnitude.tolist() == pytest.approx([120.0, 240.0])
    assert "2 octave bands in the fitted range, 4 needed" in est.reason
    assert "wavelengths 120.0-240.0 um" in est.reason


def test_refuses_a_constant_field_and_a_range_with_too_few_blocks():
    est = estimate_gamma(np.ones(4096), UM)
    assert est.refused and "no detail" in est.reason
    f = grf((4096,), 1.0, np.random.default_rng(904))
    est = estimate_gamma(f, UM, block=Q_(1024.0, "um"))
    assert est.refused and "4 bootstrap blocks" in est.reason


# --- how much of the ladder a fitted range resolves --------------------------------------------------

def test_ladder_coverage_counts_only_the_levels_the_fitted_bands_reach():
    f = grf((16384,), 1.0, np.random.default_rng(905))
    est = estimate_gamma(f, Q_(30.0, "um"), fit_range=(Q_(120.0, "um"), Q_(960.0, "um")))
    first, last, frac = ladder_coverage(est, W, 6)
    c = FEATURE_WAVELENGTH[1]
    assert first == pytest.approx(np.log2(1084.0 / (960.0 / c)) - 0.5)
    assert last == pytest.approx(np.log2(1084.0 / (120.0 / c)) + 0.5)
    assert frac == pytest.approx((last - first) / 6.0) and 0.6 < frac < 0.72
    coarse = estimate_gamma(grf((91, 91), 1.0, np.random.default_rng(906)), Q_(30.0, "um"))
    assert ladder_coverage(coarse, W, 6)[2] < 0.5                              # two bands: under half the ladder
    with pytest.raises(BareFloatError):
        ladder_coverage(est, 1084.0, 6)


# --- command line --------------------------------------------------------------------------------------

def _gamma_file(tmp_path):
    src = ROOT / "data" / "derived" / "gamma_estimate.json"
    doc = json.loads(src.read_text(encoding="utf-8"))
    doc["measured_from_spectrum"] = None                                       # the slot under test, empty
    doc.pop("measured_from_spectrum_provenance", None)
    dst = tmp_path / "gamma_estimate.json"
    dst.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return dst


def test_cli_prints_and_writes_only_under_write(tmp_path, capsys):
    path = tmp_path / "profile.npy"
    np.save(path, grf((16384,), 1.0, np.random.default_rng(907)))
    gfile = _gamma_file(tmp_path)
    before = gfile.read_bytes()

    assert G.main([str(path), "--spacing-um", "5", "--gamma-file", str(gfile)]) == G.EXIT_OK
    out = capsys.readouterr().out
    assert "gamma (rms) = 0." in out and "95 % CI" in out and "wavelengths 20.0-10240.0 um" in out
    assert "resolves levels" in out
    assert gfile.read_bytes() == before                                        # no --write, no change

    assert G.main([str(path), "--spacing-um", "5", "--gamma-file", str(gfile), "--write"]) == G.EXIT_ERROR
    assert "--source" in capsys.readouterr().err and gfile.read_bytes() == before

    args = [str(path), "--spacing-um", "5", "--gamma-file", str(gfile), "--write", "--source", "synthetic H=1"]
    assert G.main(args + ["--lambda-min-um", "320", "--lambda-max-um", "2560"]) == G.EXIT_ERROR   # coarse bands only
    assert "--partial-ok" in capsys.readouterr().err and gfile.read_bytes() == before

    assert G.main(args) == G.EXIT_OK
    capsys.readouterr()
    doc = json.loads(gfile.read_text(encoding="utf-8"))
    old = json.loads(before)
    assert doc["measured_from_spectrum"] == pytest.approx(0.5, rel=TOL)
    prov = doc["measured_from_spectrum_provenance"]
    assert prov["source"] == "synthetic H=1" and prov["file"] == "profile.npy" and len(prov["sha256"]) == 64
    assert prov["fitted_wavelength_um"] == pytest.approx([20.0, 10240.0])
    assert prov["ci95"][0] < doc["measured_from_spectrum"] < prov["ci95"][1]
    assert prov["ladder"]["fraction_resolved"] == pytest.approx(1.0)
    for k in old:                                                              # nothing else is touched
        if k not in ("measured_from_spectrum", "updated"):
            assert doc[k] == old[k]


def test_cli_refuses_and_does_not_write(tmp_path, capsys):
    path = tmp_path / "smooth.npy"
    np.save(path, shaped_noise((65536,), lambda k: np.exp(-0.5 * (2 * np.pi * k * 32.0) ** 2),
                               np.random.default_rng(908)))
    gfile = _gamma_file(tmp_path)
    before = gfile.read_bytes()
    code = G.main([str(path), "--spacing-um", "5", "--gamma-file", str(gfile), "--write", "--source", "x"])
    cap = capsys.readouterr()
    assert code == G.EXIT_REFUSED and "REFUSED" in cap.out and "not written" in cap.err
    assert gfile.read_bytes() == before


def test_cli_runs_as_a_module_and_reads_text_maps(tmp_path):
    path = tmp_path / "map.csv"
    np.savetxt(path, grf((256, 256), 1.0, np.random.default_rng(909)), delimiter=",")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    run = subprocess.run([sys.executable, "-m", "asterism.metrics.gamma", str(path), "--spacing-um", "30",
                          "--json", "--n-boot", "200"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert run.returncode == G.EXIT_OK, run.stderr
    doc = json.loads(run.stdout)
    assert doc["ndim"] == 2 and doc["shape"] == [256, 256] and doc["n_scales_fitted"] == 4
    assert doc["gamma"] == pytest.approx(0.5, rel=0.1)                         # a small map: four bands
    assert doc["ladder"]["w_um"] == 1084.0
