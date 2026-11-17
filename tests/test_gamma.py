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

What changed after the first runs, and why (the tolerances did not): the band is now a fourth
difference followed by the window, because the window alone read 0.38 on the field of the
H = 3 case below (true 0.125; seen with a scratch script, the case itself was first run on the
new band); the significance of a band's misfit has a Gaussian sampling floor, because the
bootstrap alone refused a true power law at its coarsest band (the first pytest run failed
``test_same_seed_same_numbers`` on a refused field). The transfer numbers an octave off
centre, the ladder's band centres (multiples of four pixels) and the cubic-trend and
resolution tests follow from that redesign. One expectation failed and is kept as a strict
xfail.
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
                                    gamma_from_spectral_exponent, ladder_coverage,
                                    spectral_exponent)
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


def correlated_noise(n, length_px, rng):
    """Gaussian-correlated noise: one correlation length, no power law anywhere."""
    return shaped_noise((n,), lambda k: np.exp(-0.5 * (2 * np.pi * k * length_px) ** 2), rng)


def disc_average(f, radius_px):
    """``f`` averaged over a sliding disc (periodic), as the published maps are over 0.5 mm."""
    n0, n1 = f.shape
    yy, xx = np.mgrid[0:n0, 0:n1]
    disc = np.hypot(np.minimum(xx, n1 - xx), np.minimum(yy, n0 - yy)) <= radius_px
    return sfft.irfftn(sfft.rfftn(f) * sfft.rfftn(disc / disc.sum()), s=f.shape)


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
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    cfg = {"scene": dict(base["scene"])}
    cfg["scene"].update(kinds=["centroid"], n_levels=n_levels, gamma=gamma,
                        amplitude_model="ladder")
    roi_um = 1000.0 * float(cfg["scene"]["roi_mm"])
    x = -roi_um / 2 + dx_um * np.arange(int(round(roi_um / dx_um)))
    w_um = float(W.to("um").magnitude)
    parts = []
    for k in range(n_scenes):
        scene = generate_scene(cfg, W, np.random.default_rng(seed + k))
        f = np.zeros(x.size, dtype=complex)
        for pos, lv, amp in zip(scene.positions().to("um").magnitude, scene.levels(),
                                scene.amplitudes()):
            fwhm = w_um / 2.0 ** lv
            sig = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            height = amp * (w_um / fwhm if integrated else 1.0)
            f += height * np.exp(-0.5 * ((x - pos) / sig) ** 2)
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
    assert gamma_from_spectral_exponent(0.0, 2) == pytest.approx(2.0)        # white noise: 2**(d/2)
    for g in (0.125, 0.354, 0.5, 0.9):
        assert gamma_from_spectral_exponent(spectral_exponent(g, 2), 2) == pytest.approx(g)


def _transfer(u):
    """The band's transfer at u = k * lambda, written out from the module docstring."""
    sig2 = np.log(2.0) / 4.0
    s = np.pi * sig2
    window = np.exp((s**2 - (np.log(u) + s) ** 2) / (2 * sig2))
    return (np.sin(np.pi * u / 4) / np.sin(np.pi / 4)) ** 4 * window


def test_a_band_has_unit_gain_at_its_centre_and_the_documented_transfer_an_octave_away():
    assert _transfer(1.0) == pytest.approx(1.0)
    assert _transfer(0.5) == pytest.approx(0.189, abs=0.001)
    assert _transfer(2.0) == pytest.approx(0.113, abs=0.001)
    u = np.linspace(0.8, 1.25, 451)
    assert u[int(np.argmax(_transfer(u)))] == pytest.approx(1.0, abs=0.002)   # the peak is there
    x = np.arange(16384)
    est = estimate_gamma(3.0 * np.sin(2 * np.pi * x / 64.0), UM, n_boot=10)
    c = dict(zip(est.wavelengths.to("um").magnitude.round(6).tolist(), est.contrast))
    rms = 3.0 / np.sqrt(2.0)
    assert c[64.0] == pytest.approx(rms, rel=0.01)
    assert c[32.0] == pytest.approx(_transfer(0.5) * rms, rel=0.02)        # seen at half its centre
    assert c[128.0] == pytest.approx(_transfer(2.0) * rms, rel=0.02)           # ... and at twice


def test_a_cubic_trend_has_no_detail_at_any_scale():
    """Four vanishing moments, exactly: what lets a band ten octaves down be 1e-9 of the field."""
    x = np.linspace(-1.0, 1.0, 8192)
    est = estimate_gamma(5.0 + 3.0 * x - 2.0 * x**2 + 4.0 * x**3, UM, n_boot=10)
    assert np.all(est.contrast < 1e-12)
    yy, xx = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256), indexing="ij")
    est = estimate_gamma(1.0 + xx - yy + xx * yy + xx**3 - 2 * yy**2 * xx, UM, n_boot=10)
    assert np.all(est.contrast < 1e-12)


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
    peak = [float(np.max(np.abs(d))) for d, _ in G.band_details(bump, wl)]
    assert wl[int(np.argmax(peak))] == lam


def test_spacing_must_be_a_quantity_and_the_field_a_finite_profile_or_map():
    f = np.random.default_rng(0).standard_normal(4096)
    with pytest.raises(BareFloatError):
        estimate_gamma(f, 1.0)
    with pytest.raises(BareFloatError):
        estimate_gamma(f, UM, fit_range=(8.0, 64.0))
    with pytest.raises(BareFloatError):
        estimate_gamma(f, UM, resolution=30.0)
    with pytest.raises(ValueError):
        estimate_gamma(np.zeros((4, 4, 4)), UM)
    with pytest.raises(ValueError):
        estimate_gamma(np.where(np.arange(4096) == 7, np.nan, f), UM)
    with pytest.raises(ValueError):
        estimate_gamma(f, UM, min_wavelength=Q_(2.0, "um"))                    # below 4 pixels
    with pytest.raises(ValueError):
        estimate_gamma(f, UM, min_wavelength=Q_(6.0, "um"))                    # not a multiple of 4
    assert estimate_gamma(f, UM, min_wavelength=Q_(8.0, "um")).wavelengths.magnitude[0] == 8.0
    with pytest.raises(ValueError):
        estimate_gamma(f, UM, statistic="peak")


def test_same_seed_same_numbers():
    f = grf((16384,), 1.0, np.random.default_rng(3))
    a = estimate_gamma(f, UM, seed=11)
    b = estimate_gamma(f, UM, seed=11)
    assert a.gamma == b.gamma and a.ci95 == b.ci95
    assert np.array_equal(a.contrast, b.contrast) and np.array_equal(a.flatness, b.flatness)
    assert estimate_gamma(f, UM, seed=12).ci95 != a.ci95               # the seed is the bootstrap's


# --- self-similar textures: Gaussian random fields of given spectral slope ------------------------

@pytest.mark.parametrize("hurst", [0.5, 1.0, 1.5, 3.0])
def test_1d_gaussian_field_recovers_gamma(hurst):
    truth = 2.0 ** -hurst
    est = estimate_gamma(grf((65536,), hurst, np.random.default_rng(100)), UM)
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(truth, rel=TOL)
    assert est.fits["local"].gamma == pytest.approx(truth, rel=TOL)
    assert abs(est.codimension) < 0.15                                      # a texture: local = rms
    assert spectral_exponent(est.gamma, 1) == pytest.approx(1 + 2 * hurst, abs=0.15)


@pytest.mark.parametrize("hurst", [0.5, 1.0, 1.5, 3.0])
def test_2d_gaussian_field_recovers_gamma(hurst):
    truth = 2.0 ** -hurst
    est = estimate_gamma(grf((1024, 1024), hurst, np.random.default_rng(200)), Q_(30.0, "um"))
    assert not est.refused, est.reason
    assert est.ndim == 2 and est.gamma == pytest.approx(truth, rel=TOL)
    assert est.fits["local"].gamma == pytest.approx(truth, rel=TOL)
    assert abs(est.codimension) < 0.15
    assert np.all(np.abs(est.flatness[est.fitted][:3] - 3.0) < 0.3)           # Gaussian: flatness 3
    assert est.fitted_range.to("um").magnitude.tolist() == pytest.approx([120.0, 3840.0])


@pytest.mark.parametrize("hurst", [1.0, 3.0])
def test_a_crop_recovers_gamma_as_a_periodic_field_does_1d(hurst):
    """A real map is a crop: no periodicity, and for a steep spectrum the border leaks into
    every band unless the large scales are removed before anything is filtered."""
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
    f = grf((256, 32768), 1.0, np.random.default_rng(500))                    # PSD |k|**-4 in 2-D
    est = estimate_gamma(f[0], UM, fit_range=(Q_(4.0, "um"), Q_(256.0, "um")))
    assert not est.refused, est.reason
    assert est.ndim == 1 and est.gamma == pytest.approx(0.5, rel=TOL)


def _coverage(shape, n_seeds, base):
    inside, refused, width = 0, 0, []
    for seed in range(n_seeds):
        est = estimate_gamma(grf(shape, 1.0, np.random.default_rng(base + seed)), UM, seed=seed)
        refused += est.refused
        if not est.refused:
            inside += est.ci95[0] <= 0.5 <= est.ci95[1]
            width.append(est.ci95[1] - est.ci95[0])
    return inside, refused, float(np.median(width))


def test_the_stated_interval_holds_the_truth_1d():
    inside, refused, width = _coverage((65536,), 20, 1000)
    assert refused == 0
    assert inside >= 16, f"truth inside the interval in {inside} of 20 (median width {width:.4f})"


def test_the_stated_interval_holds_the_truth_2d():
    inside, refused, width = _coverage((512, 512), 12, 2000)
    assert refused == 0
    assert inside >= 9, f"truth inside the interval in {inside} of 12 (median width {width:.4f})"


# --- edge-dominated fields: the RMS ratio is 2**-1/2 whatever the jumps are -----------------------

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
    assert 1.8 < np.exp(np.mean(np.log(ratio))) < 2.2                     # doubles per octave finer
    assert np.all((ratio > 1.5) & (ratio < 2.5))


def test_piecewise_constant_map_reads_root_half_on_the_spectrum_and_one_locally():
    f = cartoon(1024, 12, 150.0, 400.0, np.random.default_rng(700))
    est = estimate_gamma(f, UM, fit_range=(Q_(8.0, "um"), Q_(64.0, "um")))
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(2.0 ** -0.5, rel=TOL)                    # S ~ k**-3 in a map
    local = est.fits["local"]
    assert not local.refused, local.reason
    assert local.gamma == pytest.approx(1.0, rel=TOL_LOCAL_EDGES)
    assert est.codimension == pytest.approx(1.0, abs=0.3)


# --- ladders built the way the harness builds scenes ----------------------------------------------

# At 1.5 um per pixel the bands sit at 6 * 2**j um. The four from 96 to 768 um are the ones
# in which levels 5, 4, 3, 2 of an 8-level ladder (0..7) are strongest (90, 181, 362, 723 um),
# with two levels to spare at either end of the ladder.
LADDER_KW = dict(fit_range=(Q_(96.0, "um"), Q_(768.0, "um")))


def _ladder_estimate(gamma, **kw):
    f, roi_um = ladder_profile(gamma, 16, 1.5, seed=800, **kw)
    return estimate_gamma(f, Q_(1.5, "um"), statistic="local", block=Q_(roi_um, "um"), **LADDER_KW)


def test_the_ladder_fit_range_is_where_levels_two_to_five_live():
    for band, level in zip((96.0, 192.0, 384.0, 768.0), (5, 4, 3, 2)):
        assert abs(np.log2(band / level_wavelength_um(level))) < 0.1


@pytest.mark.parametrize("gamma", [0.35, 0.5, 0.7])
def test_harness_ladder_local_ratio_is_scene_gamma_and_rms_is_gamma_over_root_two(gamma):
    """One feature per level in a profile: the spectrum (RMS) reads gamma / sqrt 2, because the
    features' share of the profile halves with every level; the local statistic reads gamma."""
    est = _ladder_estimate(gamma)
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
    est = _ladder_estimate(0.35, integrated=True)
    assert not est.refused, est.reason
    assert est.gamma == pytest.approx(0.70, rel=TOL)
    assert est.fits["rms"].gamma == pytest.approx(0.35 * np.sqrt(2.0), rel=TOL)


@pytest.mark.xfail(strict=True, reason=(
    "Measured on the first run: the estimate is 0.500005 and the stated interval "
    "0.5000049-0.5000056. The truth is 5e-6 outside an interval 7e-7 wide. Sixteen scenes of "
    "one ladder differ only in where the features sit on the pixel grid, so resampling scenes "
    "has nothing to resample: the interval is the spread over the map, not the error of the "
    "model (module docstring, Limits)."))
def test_harness_ladder_stated_interval_holds_scene_gamma():
    est = _ladder_estimate(0.5)
    assert not est.refused, est.reason
    assert est.ci95[0] <= 0.5 <= est.ci95[1], f"gamma {est.gamma:.4f}, interval {est.ci95}"


def test_harness_ladder_is_refused_beyond_its_own_levels():
    """Below the finest level and above the coarsest there is no ladder: over every measurable
    band the contrast is not a power law, and no number comes back."""
    f, roi_um = ladder_profile(0.5, 16, 1.5, seed=800)
    est = estimate_gamma(f, Q_(1.5, "um"), block=Q_(roi_um, "um"))
    assert est.refused and est.gamma is None and est.ci95 is None
    assert "not a power law" in est.reason


# --- refusals -------------------------------------------------------------------------------------

def _assert_refused_as_not_a_power_law(est):
    assert est.refused and est.gamma is None and est.ci95 is None
    assert "not a power law" in est.reason and "dB" in est.reason
    assert "fitted range: wavelengths" in est.reason
    assert est.fit.misfit_db > est.max_misfit_db and est.fit.misfit_z > G.MISFIT_Z
    with pytest.raises(NotAPowerLaw):
        est.scalar()
    assert "REFUSED" in est.report()


def test_refuses_a_field_with_a_single_correlation_length():
    f = correlated_noise(65536, 32.0, np.random.default_rng(900))
    _assert_refused_as_not_a_power_law(estimate_gamma(f, UM))


def test_refuses_a_power_law_with_a_noise_floor():
    rng = np.random.default_rng(901)
    f = grf((65536,), 1.0, rng) + 1e-2 * rng.standard_normal(65536)
    _assert_refused_as_not_a_power_law(estimate_gamma(f, UM))


def test_refuses_a_map_smoothed_by_a_sliding_window():
    """The published maps are averages over a 0.5 mm disc sampled every 30 um (a 16.7-pixel
    window): the bands inside the window measure the window."""
    f = grf((512, 512), 0.5, np.random.default_rng(902))
    assert not estimate_gamma(f, Q_(30.0, "um")).refused
    _assert_refused_as_not_a_power_law(estimate_gamma(disc_average(f, 8.33), Q_(30.0, "um")))


def test_bands_below_the_maps_resolution_are_measured_but_never_fitted():
    """Six resolutions is the shortest wavelength a map can speak for. Told that the window is
    0.5 mm, nothing of a 15 mm map smoothed by it is left to fit; told that the resolution is
    the 30 um pixel, only the 120 um band goes."""
    f = grf((512, 512), 0.5, np.random.default_rng(902))
    est = estimate_gamma(disc_average(f, 8.33), Q_(30.0, "um"), resolution=Q_(500.0, "um"))
    lam = est.wavelengths.to("um").magnitude
    assert lam.tolist() == pytest.approx([120.0, 240.0, 480.0, 960.0, 1920.0])
    assert est.below_resolution.all() and not est.fitted.any() and np.all(est.contrast > 0)
    assert est.refused and "0 octave bands in the fitted range" in est.reason
    assert "5 band(s) shorter than 6 x the map's resolution (500 um) left out" in est.reason
    assert ladder_coverage(est, W, 6)[2] == 0.0
    est = estimate_gamma(f, Q_(30.0, "um"), resolution=Q_(30.0, "um"))
    assert est.below_resolution.tolist() == [True, False, False, False, False]
    assert not est.refused, est.reason
    assert est.fitted_range.to("um").magnitude.tolist() == pytest.approx([240.0, 1920.0])
    assert est.gamma == pytest.approx(2.0 ** -0.5, rel=TOL)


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


def test_refuses_a_field_smoother_than_the_fourth_difference_is_verified_for():
    """H = 4.5 (true gamma 0.044) is past the four vanishing moments. Written before the run:
    refused, for that reason, with no number -- which is what happened. Also written before the
    run, and wrong: that every band would then read the difference's own 2**-4 = 0.0625. The
    band ratios came out 0.040-0.050, the field's own, so the refusal is a cautious guard and
    not a measured limit; the last assertion holds that observation. (4096 pixels and bands
    from 8: at H = 4.5 the finer bands of a longer field are below round-off.)"""
    f = grf((4096,), 4.5, np.random.default_rng(911))
    est = estimate_gamma(f, UM, fit_range=(Q_(8.0, "um"), Q_(512.0, "um")))
    assert est.refused and est.gamma is None and est.ci95 is None
    assert "smoother than a difference of order 4" in est.reason
    ratio = est.contrast[est.fitted][:-1] / est.contrast[est.fitted][1:]
    assert np.all((ratio > 0.035) & (ratio < 0.055))                           # not 0.0625


# --- how much of the ladder a fitted range reaches ------------------------------------------------

def test_ladder_coverage_counts_only_the_levels_the_fitted_bands_reach():
    f = grf((16384,), 1.0, np.random.default_rng(905))
    est = estimate_gamma(f, Q_(30.0, "um"), fit_range=(Q_(120.0, "um"), Q_(960.0, "um")))
    first, last, frac = ladder_coverage(est, W, 6)
    c = FEATURE_WAVELENGTH[1]
    assert first == pytest.approx(np.log2(1084.0 / (960.0 / c)) - 0.5)
    assert last == pytest.approx(np.log2(1084.0 / (120.0 / c)) + 0.5)
    assert frac == pytest.approx((last - first) / 6.0) and 0.6 < frac < 0.72
    coarse = estimate_gamma(grf((91, 91), 1.0, np.random.default_rng(906)), Q_(30.0, "um"))
    assert ladder_coverage(coarse, W, 6)[2] < 0.5                            # two bands: under half
    with pytest.raises(BareFloatError):
        ladder_coverage(est, 1084.0, 6)


# --- command line ---------------------------------------------------------------------------------

def _gamma_file(tmp_path):
    src = ROOT / "data" / "derived" / "gamma_estimate.json"
    doc = json.loads(src.read_text(encoding="utf-8"))
    doc["measured_from_spectrum"] = None                                # the slot under test, empty
    doc.pop("measured_from_spectrum_provenance", None)
    dst = tmp_path / "gamma_estimate.json"
    dst.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return dst


def test_cli_prints_and_writes_only_under_write(tmp_path, capsys):
    path = tmp_path / "profile.npy"
    np.save(path, grf((16384,), 1.0, np.random.default_rng(907)))
    gfile = _gamma_file(tmp_path)
    before = gfile.read_bytes()
    base = [str(path), "--spacing-um", "5", "--gamma-file", str(gfile)]

    assert G.main(base) == G.EXIT_OK
    out = capsys.readouterr().out
    assert "gamma (rms) = 0." in out and "95 % CI" in out
    assert "wavelengths 20.0-10240.0 um" in out and "reach levels" in out
    assert gfile.read_bytes() == before                                      # no --write, no change

    assert G.main(base + ["--write"]) == G.EXIT_ERROR
    assert "--source" in capsys.readouterr().err and gfile.read_bytes() == before

    assert G.main(base + ["--write", "--source", "synthetic H=1"]) == G.EXIT_ERROR
    assert "--resolution-um" in capsys.readouterr().err and gfile.read_bytes() == before

    full = base + ["--write", "--source", "synthetic H=1", "--resolution-um", "2"]
    coarse = ["--lambda-min-um", "320", "--lambda-max-um", "2560"]            # levels 0 to 3.7 only
    assert G.main(full + coarse) == G.EXIT_ERROR
    assert "--partial-ok" in capsys.readouterr().err and gfile.read_bytes() == before

    assert G.main(full) == G.EXIT_OK
    capsys.readouterr()
    doc = json.loads(gfile.read_text(encoding="utf-8"))
    old = json.loads(before)
    assert doc["measured_from_spectrum"] == pytest.approx(0.5, rel=TOL)
    prov = doc["measured_from_spectrum_provenance"]
    assert prov["source"] == "synthetic H=1" and prov["file"] == "profile.npy"
    assert len(prov["sha256"]) == 64 and prov["resolution_um"] == 2.0
    assert prov["fitted_wavelength_um"] == pytest.approx([20.0, 10240.0])
    assert prov["ci95"][0] < doc["measured_from_spectrum"] < prov["ci95"][1]
    assert prov["ladder"]["fraction_reached"] == pytest.approx(1.0)
    for k in old:                                                          # nothing else is touched
        if k not in ("measured_from_spectrum", "updated"):
            assert doc[k] == old[k]


def test_cli_refuses_and_does_not_write(tmp_path, capsys):
    path = tmp_path / "smooth.npy"
    np.save(path, correlated_noise(65536, 32.0, np.random.default_rng(908)))
    gfile = _gamma_file(tmp_path)
    before = gfile.read_bytes()
    code = G.main([str(path), "--spacing-um", "5", "--gamma-file", str(gfile), "--write",
                   "--source", "x", "--resolution-um", "5"])
    cap = capsys.readouterr()
    assert code == G.EXIT_REFUSED and "REFUSED" in cap.out and "not written" in cap.err
    assert gfile.read_bytes() == before


def test_cli_runs_as_a_module_and_reads_text_maps(tmp_path):
    path = tmp_path / "map.csv"
    np.savetxt(path, grf((256, 256), 1.0, np.random.default_rng(909)), delimiter=",")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    run = subprocess.run([sys.executable, "-m", "asterism.metrics.gamma", str(path),
                          "--spacing-um", "30", "--json", "--n-boot", "200"],
                         capture_output=True, text=True, env=env, cwd=tmp_path)
    assert run.returncode == G.EXIT_OK, run.stderr
    doc = json.loads(run.stdout)
    assert doc["ndim"] == 2 and doc["shape"] == [256, 256] and doc["n_scales_fitted"] == 4
    assert doc["gamma"] == pytest.approx(0.5, rel=0.1)                     # a small map: four bands
    assert doc["ladder"]["w_um"] == 1084.0
