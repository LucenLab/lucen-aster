"""gamma from a map: contrast per dyadic scale, its per-octave ratio, and when not to quote one.

The appendix (C.7.1) says the contrast decay per recursion level is "extractable today from the
deposited maps (spatial power spectrum of the neural response)". This module is that
extraction and the conditions under which it means something. docs/studies/gamma_data_search.md
records what the deposited maps are and what they can support.

What is measured
----------------
The field (a 1-D profile or a 2-D map, real or complex) is split into bands one octave apart,
band j centred on the wavelength lambda_j = lambda_min * 2**j. A band is made in two steps:

1. the fourth difference of the field at a lag of a quarter wavelength (in a map, the
   five-point Laplacian at that lag, twice), taken only where the stencil fits. It is exact
   and local, and it annihilates any cubic trend before anything else touches the data;
2. an isotropic log-Gaussian window in the Fourier domain, on the differenced field reflected
   at its borders.

Step 1 is there because of the range that matters: at gamma = 0.125 the detail ten octaves
below the largest scale is 1e-9 of the field, and a window applied to the raw field lets the
border through at 1e-6 (the window alone, the first version of this module, read 0.38 on the
field of the H = 3 test, true value 0.125, and did not refuse). After the difference the
large scales are gone and the window only shapes the band. The lag
scales with the wavelength, so every band is an exact dilation of every other and a power law
is measured without a pixel-scale correction. Transfer, with u = k * lambda_j:

    T(u) = [sin(pi u / 4) / sin(pi / 4)]**4
           * exp(-(ln u + s)**2 / (2 sigma**2) + s**2 / (2 sigma**2))

sigma**2 = ln 2 / 4 and s = pi sigma**2 put the peak at u = 1 with unit gain (in a map, along
the axes; up to 24 % more along the diagonals). T is 0.19 an octave below the centre frequency
and 0.11 an octave above. Three statistics of the detail D_j are taken over the pixels further
than ``margin`` wavelengths from the border of the differenced field (the cone of influence):

    contrast   c_j = sqrt(<|D_j|^2>)                 RMS amplitude; what a power spectrum gives
    local      a_j = sqrt(<|D_j|^4> / <|D_j|^2>)     amplitude where the band's energy sits
    flatness   F_j = <|D_j|^4> / <|D_j|^2>^2         3 for a real Gaussian field

gamma is the amplitude ratio between features one dyadic scale apart, finer over coarser:
log2 of the statistic is regressed on log2(lambda_j) over the fitted bands (weights: the
number of independent samples, N_valid / lambda_j**d) and gamma = 2**(-slope). The interval is
a block bootstrap: the map is cut into blocks one largest-fitted-wavelength wide, blocks are
resampled with replacement (the same draw for every band, so the dependence between scales
is kept) and the fit is repeated; the 2.5 and 97.5 percentiles are reported.

Relation to a power-spectrum slope
----------------------------------
For a stationary field in d dimensions whose d-dimensional power spectral density is
S(k) ~ |k|**(-beta), the variance in an octave band is the integral of S over a shell,
~ k**(d - beta), so the RMS contrast goes as lambda**H with H = (beta - d) / 2 and

    gamma = 2**(-H) = 2**(-(beta - d) / 2),        beta = d + 2 log2(1 / gamma).

gamma = 0.5 is H = 1 (beta = 3 for a profile, 4 for a map, 5 for a volume); the volume-scaling
range 0.354-0.125 is H = 1.5-3. H does not depend on the dimension of the CUT: a profile
through an isotropic map has beta_1 = beta_2 - 1 and the same H. It does depend on a
PROJECTION: a map integrated through a depth larger than the scale has H + 1/2 (gamma smaller
by sqrt 2), which is how an optical map with a 1 mm sensing depth differs from a slice.
White noise is beta = 0, gamma = 2**(d/2) > 1: contrast that grows towards fine scales.

Texture against edges -- what the RMS ratio is and is not
---------------------------------------------------------
* Self-similar texture (space-filling, e.g. a Gaussian random field): contrast and local
  amplitude have the same ratio, F_j is the same at every scale, and that ratio is the
  amplitude ratio of the fluctuations themselves. This is the only case in which the spectral
  gamma is the feature-amplitude gamma.
* Piecewise-smooth (edge-dominated) field: the detail at scale lambda is non-zero only within
  about lambda of an edge and is as large there as the jump, at every scale. The RMS ratio is
  therefore 2**(-1/2) = 0.707 in any dimension (S ~ k**-2 for a profile, k**-3 for a map: an
  edge set has co-dimension one), whatever the jumps are: it measures how the edges' share of
  the area shrinks, not how any amplitude decays. The local ratio is 1 and F_j doubles per
  octave. Reading 0.707 off the spectrum of such a field as "contrast decay per level" would
  be wrong; the peel finds an edge at full amplitude at every scale.
* Sparse compact features (the harness ladder read the appendix's way, level l = a feature of
  size w / 2**l, one per level): with N_l ~ 2**(D l) features per level the RMS ratio is
  gamma_local * 2**(-(d - D) / 2), the local ratio is gamma_local. One feature per level in a
  profile (D = 0, d = 1) reads gamma_local / sqrt 2 on the spectrum.

So ``local / rms`` is the diagnostic: 1 for a texture, sqrt 2 per octave for edges, 2**(d/2)
for isolated blobs; ``codimension`` in the report is 2 log2 of it. tests/test_gamma.py holds
all three cases.

And the harness's own gamma (``scene.gamma``, forward/primitives.py) is a third thing: the
ratio of the amplitudes the OPERATOR sees, i.e. of each feature's integral over the resolution
cell. A feature of size s and local amplitude a has integral a * s**d, so for the appendix's
ladder gamma_scene = gamma_local * 2**(-d): a map's gamma_local = 0.5 is scene.gamma = 0.25
for features compact in one dimension and 0.0625 in three. Which of these the appendix's 0.5
is has to be decided before a measured number is put in data/derived/gamma_estimate.json;
this module reports the RMS and the local ratio and converts neither.

Refusals
--------
``GammaEstimate.gamma`` is None, with the range and the misfit in ``reason``, when
* fewer than MIN_SCALES octave bands lie in the fitted range (a bend cannot be told from a
  power law on fewer);
* a fitted band departs from the fitted power law by more than ``max_misfit_db`` (amplitude
  dB) and by more than MISFIT_Z standard deviations of its own residual (the larger of the
  bootstrap value and what a Gaussian field with N_valid / lambda**d independent samples
  would give): the single ratio then mispredicts the contrast at that scale, which is what
  the octave law consumes;
* fewer than MIN_BLOCKS bootstrap blocks fit in the map (no interval, so no number);
* the ratio comes out below GAMMA_FLOOR = 2**-3.5 (see Limits);
* a fitted band has no detail at all.
A departure larger than the tolerance that is within its sampling noise is not a refusal: the
number is returned with its (wide) interval and ``reason`` says so.

Limits
------
Band centres are multiples of four pixels (the lag is a whole number of pixels); the finest is
4 pixels, half the Nyquist frequency. The coarsest is the shortest side over 2 * margin + 4
(a band loses half a wavelength to the difference and ``margin`` wavelengths to the cone of
influence on each side, and three must be left). The difference has four vanishing moments
and the tests reach gamma = 0.125 (H = 3), periodic and cropped. Below GAMMA_FLOOR = 2**-3.5
= 0.088 the estimator refuses rather than vouch for itself. That guard is cautious, not a
measured limit: on the one field tried beyond it (periodic, H = 4.5) the band ratios were
still the field's own (0.040-0.050 for a true 0.044, the window's low side helping the
difference), and no crop that smooth was tried.

A band below the map's own resolution measures the instrument that made the map, and it can
do so as a clean power law: a red field averaged over a sliding disc reads 0.21-0.28 per
octave inside the disc, white noise through the same disc 0.61-0.74 (the disc's rim is an
edge; experiments/probes/gamma_probe.py prints both). Nothing in the data says where that
sets in, so it is an input: with ``resolution``
(the map's PSF FWHM or averaging-window diameter) only bands at least RESOLUTION_WAVELENGTHS
resolutions long are fitted (a Gaussian PSF takes under 1 dB off such a band, a disc 0.3 dB).
Without it every band is taken at face value.

Pixels are assumed square. The bootstrap treats blocks one coarsest wavelength wide as
independent, which at the coarsest band they are not quite; the interval is the sampling
spread of the slope over the map, not a bound on how far the field is from a power law (a
deterministic ladder has an interval of width 1e-6).

Command line: ``python -m asterism.metrics.gamma MAP --spacing-um 30`` (see :func:`main`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from scipy import fft as sfft

from ..units import Q_, Quantity, db_from_amplitude_ratio, quantities, require_quantity

ORDER = 4                        # order of the difference = its vanishing moments (even)
BAND_SIGMA_LN = float(np.sqrt(np.log(2.0)) / 2.0)             # log-Gaussian window, sigma of ln k
WINDOW_SHIFT = ORDER * (np.pi / 4.0) * BAND_SIGMA_LN**2       # ln(window centre / band centre)
BAND_GAIN = float((4.0 * np.sin(np.pi / 4.0) ** 2) ** (ORDER // 2)
                  * np.exp(-0.5 * (WINDOW_SHIFT / BAND_SIGMA_LN) ** 2))  # both steps, at the centre
MIN_WAVELENGTH_PX = 4.0          # finest band centre: a lag of one pixel
MARGIN_WAVELENGTHS = 2.0         # cone of influence dropped at each border, per band
MIN_INTERIOR_WAVELENGTHS = 3.0   # what must be left of the shortest side at the coarsest band
PAD_WAVELENGTHS = 2.0            # reflection padding, in window wavelengths
RESOLUTION_WAVELENGTHS = 6.0     # shortest fitted band, in units of the map's own resolution
GAMMA_FLOOR = float(2.0 ** -(ORDER - 0.5))   # below this the estimator is unverified and refuses
MIN_SCALES = 4                   # fewer fitted bands than this and a power law is untestable
MIN_BLOCKS = 8                   # fewer bootstrap blocks than this and there is no interval
MAX_BLOCKS = 4096                # more than this and the blocks are made larger (memory)
MAX_MISFIT_DB = 1.0              # a fitted band may sit this far (amplitude dB) off the line
MISFIT_Z = 3.0                   # ... or further, if within this many sigma of its noise
STATISTICS = ("rms", "local")
# A Gaussian bump of FWHM s is strongest in the band at FEATURE_WAVELENGTH[d] * s:
# k**d * exp(-2 pi**2 k**2 sigma**2) peaks at k = sqrt(d) / (2 pi sigma), sigma = s / 2.355.
FEATURE_WAVELENGTH = {1: float(2.0 * np.pi / (2.0 * np.sqrt(2.0 * np.log(2.0)))),
                      2: float(2.0 * np.pi / (2.0 * np.sqrt(2.0 * np.log(2.0))) / np.sqrt(2.0))}


class NotAPowerLaw(ValueError):
    """Raised by :meth:`GammaEstimate.scalar` when the estimate was refused."""


def gamma_from_spectral_exponent(beta: float, ndim: int) -> float:
    """gamma = 2**(-(beta - d) / 2) for a d-dimensional power spectral density ~ |k|**(-beta)."""
    return float(2.0 ** (-(float(beta) - int(ndim)) / 2.0))


def spectral_exponent(gamma: float, ndim: int) -> float:
    """beta = d + 2 log2(1 / gamma): the d-dimensional PSD exponent of a texture of this gamma."""
    if not gamma > 0.0:
        raise ValueError(f"gamma must be positive; got {gamma}")
    return float(int(ndim) + 2.0 * np.log2(1.0 / float(gamma)))


@dataclass(frozen=True)
class ScalingFit:
    """One statistic's power-law fit over the fitted bands. ``gamma`` is None when refused."""

    statistic: str
    gamma: float | None
    ci95: tuple | None
    refused: bool
    reason: str
    misfit_db: float              # largest |residual| of a fitted band from the line, amplitude dB
    misfit_z: float               # that residual over the sd of the same residual
    residual_db: tuple            # per fitted band, finest first
    n_boot_ok: int

    @property
    def hurst(self) -> float | None:
        return None if self.gamma is None else float(-np.log2(self.gamma))


@dataclass(frozen=True)
class GammaEstimate:
    """Per-scale contrasts and the fits of both statistics. ``gamma`` and ``ci95`` are those of
    ``statistic`` and are None when that fit was refused; ``reason`` then carries the fitted
    range and the misfit."""

    statistic: str
    ndim: int
    shape: tuple
    spacing: Quantity
    wavelengths: Quantity         # (J,) band centres, finest first
    fitted: np.ndarray            # (J,) bool
    below_resolution: np.ndarray  # (J,) bool: left out because shorter than 6 resolutions
    contrast: np.ndarray          # (J,) RMS of the detail, in the field's own units
    local_amplitude: np.ndarray   # (J,) sqrt(<|D|^4> / <|D|^2>)
    flatness: np.ndarray          # (J,)
    n_valid: np.ndarray           # (J,) pixels outside the cone of influence
    fits: dict                    # {"rms": ScalingFit, "local": ScalingFit}
    resolution: Quantity | None
    n_blocks: int
    n_boot: int
    seed: int
    margin: float
    max_misfit_db: float

    @property
    def fit(self) -> ScalingFit:
        return self.fits[self.statistic]

    @property
    def gamma(self) -> float | None:
        return self.fit.gamma

    @property
    def ci95(self) -> tuple | None:
        return self.fit.ci95

    @property
    def refused(self) -> bool:
        return self.fit.refused

    @property
    def reason(self) -> str:
        return self.fit.reason

    @property
    def fitted_range(self) -> Quantity | None:
        """(2,) smallest and largest fitted band centre, or None when no band is fitted."""
        lam = np.asarray(self.wavelengths.to("um").magnitude, dtype=float)[self.fitted]
        return Q_(np.array([lam.min(), lam.max()]), "um") if lam.size else None

    @property
    def codimension(self) -> float | None:
        """2 log2(gamma_local / gamma_rms): 0 for a texture, 1 for edges, d for isolated blobs.
        None unless both fits returned a number."""
        g_r, g_l = self.fits["rms"].gamma, self.fits["local"].gamma
        return None if g_r is None or g_l is None else float(2.0 * np.log2(g_l / g_r))

    def scalar(self) -> float:
        """The estimate as a number, or :class:`NotAPowerLaw` carrying the range and misfit."""
        if self.gamma is None:
            raise NotAPowerLaw(self.reason)
        return self.gamma

    def as_dict(self) -> dict:
        """JSON-ready summary (what ``--write`` records as provenance, and ``--json`` prints)."""
        rng = self.fitted_range
        res = self.resolution
        rows = zip(self.wavelengths.to("um").magnitude, self.fitted, self.below_resolution,
                   self.contrast, self.local_amplitude, self.flatness, self.n_valid)
        out = {
            "statistic": self.statistic, "ndim": self.ndim, "shape": list(self.shape),
            "spacing_um": float(self.spacing.to("um").magnitude),
            "resolution_um": None if res is None else float(res.to("um").magnitude),
            "gamma": self.gamma, "ci95": list(self.ci95) if self.ci95 else None,
            "refused": self.refused, "reason": self.reason,
            "hurst": self.fit.hurst,
            "spectral_exponent": (spectral_exponent(self.gamma, self.ndim)
                                  if self.gamma is not None and self.statistic == "rms" else None),
            "fitted_wavelength_um": [float(v) for v in rng.magnitude] if rng is not None else None,
            "n_scales_fitted": int(self.fitted.sum()),
            "misfit_db": self.fit.misfit_db, "misfit_z": self.fit.misfit_z,
            "max_misfit_db": self.max_misfit_db,
            "codimension": self.codimension,
            "n_blocks": self.n_blocks, "n_boot": self.n_boot, "n_boot_ok": self.fit.n_boot_ok,
            "seed": self.seed, "margin_wavelengths": self.margin,
            "scales": [
                {"wavelength_um": float(lam), "fitted": bool(f), "below_resolution": bool(b),
                 "contrast": float(c), "local_amplitude": float(a), "flatness": float(fl),
                 "n_valid": int(n)}
                for lam, f, b, c, a, fl, n in rows
            ],
        }
        for name, f in self.fits.items():
            out[f"gamma_{name}"] = f.gamma
            out[f"ci95_{name}"] = list(f.ci95) if f.ci95 else None
        return out

    def report(self) -> str:
        """The table and the verdict, as printed by the command line."""
        lam = np.asarray(self.wavelengths.to("um").magnitude, dtype=float)
        res = ("not given: every band taken at face value" if self.resolution is None
               else f"{self.resolution.to('um').magnitude:g} um")
        lines = [
            f"{self.ndim}-D field {'x'.join(str(n) for n in self.shape)}, spacing "
            f"{self.spacing.to('um').magnitude:g} um, resolution {res}; {self.n_blocks} bootstrap "
            f"blocks, {self.n_boot} resamples, seed {self.seed}",
            "  wavelength_um  cycles/mm   contrast(rms)   local_amp  flatness  ratio_to_coarser"
            "  fit  resid_dB",
        ]
        resid = dict(zip(np.flatnonzero(self.fitted).tolist(), self.fit.residual_db))
        stat = self.contrast if self.statistic == "rms" else self.local_amplitude
        for j in range(lam.size):
            up = j + 1 < lam.size and stat[j + 1] > 0
            ratio = stat[j] / stat[j + 1] if up else float("nan")
            used = "yes" if self.fitted[j] else ("res" if self.below_resolution[j] else " no")
            lines.append(
                f"  {lam[j]:13.1f}  {1000.0 / lam[j]:9.3f}  {self.contrast[j]:14.5g}  "
                f"{self.local_amplitude[j]:10.5g}  {self.flatness[j]:8.2f}  {ratio:16.3f}  {used}  "
                + (f"{resid[j]:+8.2f}" if j in resid else ""))
        rng = self.fitted_range
        span = "no band" if rng is None else (
            f"wavelengths {rng.magnitude[0]:.1f}-{rng.magnitude[1]:.1f} um "
            f"({int(self.fitted.sum())} octave bands)")
        if self.gamma is None:
            lines.append(f"REFUSED ({self.statistic}): {self.reason}")
        else:
            lo, hi = self.ci95
            tail = ""
            if self.statistic == "rms":
                tail = (f"; H = {self.fit.hurst:.3f}, PSD exponent beta_{self.ndim} = "
                        f"{spectral_exponent(self.gamma, self.ndim):.3f}")
            lines.append(
                f"gamma ({self.statistic}) = {self.gamma:.4f}  (95 % CI {lo:.4f}-{hi:.4f}) over "
                f"{span}; worst band {self.fit.misfit_db:.2f} dB off the power law "
                f"(z = {self.fit.misfit_z:.1f}){tail}")
            if self.reason:
                lines.append(f"note: {self.reason}")
        other = self.fits["local" if self.statistic == "rms" else "rms"]
        if other.gamma is None:
            lines.append(f"gamma ({other.statistic}): refused -- {other.reason}")
        else:
            codim = "" if self.codimension is None else (
                f"; co-dimension 2 log2(local/rms) = {self.codimension:.2f} "
                "(0 texture, 1 edges, d isolated blobs)")
            lines.append(f"gamma ({other.statistic}) = {other.gamma:.4f}  (95 % CI "
                         f"{other.ci95[0]:.4f}-{other.ci95[1]:.4f}){codim}")
        return "\n".join(lines)


def _radial_frequency(shape: tuple, real: bool) -> np.ndarray:
    """|k| in cycles per pixel on the (r)fftn grid of ``shape``."""
    k2 = 0.0
    for i, n in enumerate(shape):
        f = sfft.rfftfreq(n) if (real and i == len(shape) - 1) else sfft.fftfreq(n)
        idx = [None] * len(shape)
        idx[i] = slice(None)
        k2 = k2 + f[tuple(idx)] ** 2
    return np.sqrt(k2)


def _lag_laplacian(a: np.ndarray, h: int) -> np.ndarray:
    """Second difference at lag ``h`` summed over the axes, on the points where the stencil
    fits: the result is 2 h shorter along every axis and its [i] sits at ``a``'s [i + h]."""
    core = tuple(slice(h, n - h) for n in a.shape)
    out = -2.0 * a.ndim * a[core]
    for ax, n in enumerate(a.shape):
        lo, hi = list(core), list(core)
        lo[ax], hi[ax] = slice(0, n - 2 * h), slice(2 * h, n)
        out = out + a[tuple(lo)] + a[tuple(hi)]
    return out


def _window(g: np.ndarray, lam_px: float) -> np.ndarray:
    """``g`` through the log-Gaussian window centred on ``lam_px``, on ``g``'s own support.
    ``g`` is reflected at its borders (to a fast FFT length, PAD_WAVELENGTHS beyond each
    border where the array is long enough), never wrapped; the caller drops the cone of
    influence."""
    real = not np.iscomplexobj(g)
    want = int(np.ceil(PAD_WAVELENGTHS * lam_px))
    pads = []
    for n in g.shape:
        left = min(n - 1, want)
        right = sfft.next_fast_len(n + 2 * left, real=real) - n - left
        pads.append((left, right if right <= n - 1 else left))
    padded = np.pad(g, pads, mode="reflect")
    with np.errstate(divide="ignore"):
        lnk = np.log(_radial_frequency(padded.shape, real))
    window = np.exp(-0.5 * ((lnk + np.log(lam_px)) / BAND_SIGMA_LN) ** 2)   # 0 at k = 0
    d = (sfft.irfftn(sfft.rfftn(padded) * window, s=padded.shape) if real
         else sfft.ifftn(sfft.fftn(padded) * window))
    return d[tuple(slice(p[0], p[0] + n) for p, n in zip(pads, g.shape))]


def band_details(field: np.ndarray, wavelengths_px: np.ndarray):
    """Yield (detail, offset) for each band centre (pixels, multiples of four): the ORDER-th
    difference at a quarter-wavelength lag, then the log-Gaussian window, with unit gain at
    the band centre (module docstring). ``detail`` is 2 * offset shorter than the field along
    every axis and its [i] sits at the field's [i + offset]; its outer ``margin`` wavelengths
    are the cone of influence, for the caller to drop. Internal numerical boundary: pixels."""
    a = np.asarray(field)
    a = a.astype(complex if np.iscomplexobj(a) else float)
    for lam in np.asarray(wavelengths_px, dtype=float):
        h = int(round(lam / 4.0))
        if h < 1 or abs(lam / 4.0 - h) > 1e-6:
            raise ValueError(f"band centre {lam:g} pixels is not a multiple of four")
        g = a
        for _ in range(ORDER // 2):
            g = _lag_laplacian(g, h)
        yield _window(g, lam * np.exp(WINDOW_SHIFT)) / BAND_GAIN, (ORDER // 2) * h


def _block_sums(a: np.ndarray, starts: list) -> np.ndarray:
    for ax, s in enumerate(starts):
        a = np.add.reduceat(a, s, axis=ax)
    return a.reshape(-1)


def _wls(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Weighted least squares of y (..., J) on x (J,): slope (...,) and residuals (..., J)."""
    sw = w.sum()
    xm = (w * x).sum() / sw
    ym = (y * w).sum(axis=-1, keepdims=True) / sw
    slope = ((y - ym) * (w * (x - xm))).sum(axis=-1) / (w * (x - xm) ** 2).sum()
    return slope, y - ym - slope[..., None] * (x - xm)


def _db(log2_ratio) -> np.ndarray:
    """Amplitude dB of a ratio given as its log2 (through units.py, the one place dB is made)."""
    ratio = 2.0 ** np.asarray(log2_ratio, dtype=float)
    return np.asarray(db_from_amplitude_ratio(ratio), dtype=float)


def _fit(statistic: str, x: np.ndarray, y: np.ndarray, w: np.ndarray, y_boot: np.ndarray,
         lam_um: np.ndarray, n_blocks: int, max_misfit_db: float, left_out: str) -> ScalingFit:
    """Power-law fit of one statistic over the fitted bands, with its refusals (module
    docstring). ``y`` (J,) and ``y_boot`` (R, J) are log2 of the statistic, ``x`` is log2 of
    the wavelength, ``w`` the number of independent samples per band."""
    span = "no band in the fitted range" if not lam_um.size else (
        f"wavelengths {lam_um.min():.1f}-{lam_um.max():.1f} um ({lam_um.size} octave bands)")

    def refuse(why: str, misfit=float("nan"), z=float("nan"), resid=(), n_ok=0) -> ScalingFit:
        return ScalingFit(statistic, None, None, True, f"{why}; fitted range: {span}{left_out}",
                          misfit, z, tuple(float(v) for v in resid), n_ok)

    if lam_um.size < MIN_SCALES:
        return refuse(f"{lam_um.size} octave bands in the fitted range, {MIN_SCALES} needed to "
                      "tell a power law from a bend")
    if not np.all(np.isfinite(y)):
        bad = lam_um[~np.isfinite(y)]
        return refuse(f"no detail at wavelength {bad[0]:.1f} um (the field is constant there)")
    slope, resid = _wls(x, y, w)
    resid_db = _db(resid)
    worst = int(np.argmax(np.abs(resid_db)))
    if n_blocks < MIN_BLOCKS:
        return refuse(f"{n_blocks} bootstrap blocks of one largest fitted wavelength fit in the "
                      f"map, {MIN_BLOCKS} needed for an interval", abs(resid_db[worst]),
                      resid=resid_db)
    ok = np.all(np.isfinite(y_boot), axis=1)
    n_ok = int(ok.sum())
    if n_ok < max(20, y_boot.shape[0] // 2):
        return refuse(f"only {n_ok} of {y_boot.shape[0]} bootstrap resamples had detail in "
                      "every fitted band", abs(resid_db[worst]), resid=resid_db, n_ok=n_ok)
    slope_b, resid_b = _wls(x, y_boot[ok], w)
    # Noise of a band's residual: its bootstrap sd, but never less than a Gaussian field would
    # give with w = N_valid / lambda**d independent samples (sd of ln c = 1 / sqrt(2 w); 7/3
    # of that variance for the fourth-moment statistic). Blocks one coarsest wavelength wide
    # are correlated, and at the coarsest bands the bootstrap sd alone came out about half
    # the true spread, which refused a true power law (first run of tests/test_gamma.py).
    floor = np.sqrt((7.0 / 3.0 if statistic == "local" else 1.0) / (2.0 * w)) / np.log(2.0)
    sd = np.maximum(_db(resid_b.std(axis=0)), _db(floor))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, np.abs(resid_db) / sd, np.where(np.abs(resid_db) > 0, np.inf, 0.0))
    off = (np.abs(resid_db) > max_misfit_db) & (z > MISFIT_Z)
    if off.any():
        k = int(np.argmax(np.where(off, np.abs(resid_db), -np.inf)))
        return refuse(f"not a power law: the band at {lam_um[k]:.1f} um is {resid_db[k]:+.2f} dB "
                      f"(z = {z[k]:.1f}) off the fitted line, tolerance {max_misfit_db:g} dB "
                      f"({int(off.sum())} of {lam_um.size} bands out of tolerance)",
                      abs(resid_db[k]), z[k], resid_db, n_ok)
    gamma = float(2.0 ** (-slope))
    if gamma < GAMMA_FLOOR:
        return refuse(f"the ratio is below {GAMMA_FLOOR:.3f} = 2**-{ORDER - 0.5:g}: the field is "
                      f"smoother than a difference of order {ORDER} is verified for (the tests "
                      "reach gamma = 0.125)", abs(resid_db[worst]), z[worst], resid_db, n_ok)
    lo, hi = (float(v) for v in np.percentile(2.0 ** (-slope_b), [2.5, 97.5]))
    note = ""
    if abs(resid_db[worst]) > max_misfit_db:
        note = (f"the band at {lam_um[worst]:.1f} um is {resid_db[worst]:+.2f} dB off the line, "
                f"over the {max_misfit_db:g} dB tolerance but within {MISFIT_Z:g} sigma of its "
                f"sampling noise (z = {z[worst]:.1f}): a power law is not rejected, nor well "
                "constrained there")
    return ScalingFit(statistic, gamma, (lo, hi), False, note, float(abs(resid_db[worst])),
                      float(z[worst]), tuple(float(v) for v in resid_db), n_ok)


def _um(value, name: str) -> float:
    return float(require_quantity(value, "[length]", name).to("um").magnitude)


@quantities(spacing="[length]")
def estimate_gamma(field, spacing: Quantity, *, fit_range: tuple | None = None,
                   resolution: Quantity | None = None, statistic: str = "rms",
                   min_wavelength: Quantity | None = None, block: Quantity | None = None,
                   margin: float = MARGIN_WAVELENGTHS, max_misfit_db: float = MAX_MISFIT_DB,
                   n_boot: int = 2000, seed: int = 0) -> GammaEstimate:
    """Contrast per octave band of a 1-D profile or 2-D map, and gamma with a bootstrap interval.

    ``spacing`` is the pixel pitch (square pixels). ``fit_range`` = (shortest, longest)
    wavelength to fit, as [length] quantities; None fits every measurable band, from
    ``min_wavelength`` (default 4 pixels; a multiple of 4) in octaves up to the shortest side
    over 2 * margin + 4. ``resolution`` is the map's own resolution (PSF FWHM, or the diameter
    of the window it was averaged over): bands shorter than RESOLUTION_WAVELENGTHS of it are
    measured and reported but never fitted. ``block`` overrides the bootstrap block edge
    (default: the largest fitted wavelength). ``statistic`` picks which fit ``gamma``,
    ``ci95`` and ``refused`` refer to; both are always computed. Same field, same arguments,
    same seed -> the same numbers."""
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}; got {statistic!r}")
    a = np.asarray(field)
    if a.ndim not in (1, 2):
        raise ValueError(f"field must be a 1-D profile or a 2-D map; got {a.ndim} dimensions")
    if not np.all(np.isfinite(a)):
        raise ValueError("field has non-finite values; fill or crop them before estimating")
    dx = float(spacing.to("um").magnitude)
    if not dx > 0:
        raise ValueError("spacing must be positive")
    lam0 = MIN_WAVELENGTH_PX
    if min_wavelength is not None:
        lam0 = _um(min_wavelength, "min_wavelength") / dx
        if lam0 < MIN_WAVELENGTH_PX * (1 - 1e-9) or abs(lam0 / 4.0 - round(lam0 / 4.0)) > 1e-6:
            raise ValueError(f"min_wavelength is {lam0:.3f} pixels; band centres are multiples "
                             "of four pixels (the difference is taken at a quarter wavelength)")
        lam0 = 4.0 * round(lam0 / 4.0)
    lost = 2.0 * margin + 2.0 * (ORDER // 2) / 4.0          # wavelengths, both borders together
    lam_top = min(a.shape) / (lost + MIN_INTERIOR_WAVELENGTHS)
    n_bands = int(np.floor(np.log2(lam_top / lam0) + 1e-9)) + 1 if lam_top >= lam0 else 0
    lam_px = lam0 * 2.0 ** np.arange(n_bands)
    lam_um = lam_px * dx
    fitted = np.ones(n_bands, dtype=bool)
    if fit_range is not None:
        lo, hi = (_um(v, "fit_range") for v in fit_range)
        fitted = (lam_um >= lo * (1 - 1e-9)) & (lam_um <= hi * (1 + 1e-9))
    below = np.zeros(n_bands, dtype=bool)
    left_out = ""
    if resolution is not None:
        res_um = _um(resolution, "resolution")
        below = lam_um < RESOLUTION_WAVELENGTHS * res_um * (1 - 1e-9)
        if (fitted & below).any():
            left_out = (f"; {int((fitted & below).sum())} band(s) shorter than "
                        f"{RESOLUTION_WAVELENGTHS:g} x the map's resolution ({res_um:g} um) "
                        "left out")
        fitted = fitted & ~below

    edge = float(min(a.shape))
    if fitted.any():
        edge = lam_px[fitted].max()
    elif n_bands:
        edge = lam_px.max()
    if block is not None:
        edge = _um(block, "block") / dx
    cap = int(MAX_BLOCKS ** (1.0 / a.ndim))
    per_axis = [min(cap, max(1, int(n // max(1, int(np.ceil(edge - 1e-9)))))) for n in a.shape]
    starts = [(np.arange(nb) * n) // nb for nb, n in zip(per_axis, a.shape)]
    n_blocks = int(np.prod(per_axis))

    s2 = np.zeros((n_blocks, n_bands))
    s4 = np.zeros((n_blocks, n_bands))
    cnt = np.zeros((n_blocks, n_bands))
    for j, (d, off) in enumerate(band_details(a, lam_px)):
        m = int(np.ceil(margin * lam_px[j]))
        inner = tuple(slice(off + m, n - off - m) for n in a.shape)       # on the field's grid
        e = np.zeros(a.shape)
        e[inner] = np.abs(d[tuple(slice(m, n - m) for n in d.shape)]) ** 2
        one = np.zeros(a.shape)
        one[inner] = 1.0
        s2[:, j] = _block_sums(e, starts)
        s4[:, j] = _block_sums(e * e, starts)
        cnt[:, j] = _block_sums(one, starts)

    def stats(t2, t4, n):
        """log2 contrast, log2 local amplitude (nan where a band is empty) from block totals."""
        with np.errstate(divide="ignore", invalid="ignore"):
            rms = np.where((n > 0) & (t2 > 0), 0.5 * np.log2(t2 / n), np.nan)
            loc = np.where(t2 > 0, 0.5 * np.log2(t4 / t2), np.nan)
        return rms, loc

    t2, t4, n = s2.sum(axis=0), s4.sum(axis=0), cnt.sum(axis=0)
    y_rms, y_loc = stats(t2, t4, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        flat = np.where(t2 > 0, n * t4 / t2**2, np.nan)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=int(n_boot))
    draws = draws.astype(float)
    b_rms, b_loc = stats(draws @ s2, draws @ s4, draws @ cnt)

    x = np.log2(lam_px[fitted])
    w = n[fitted] / lam_px[fitted] ** a.ndim
    common = (lam_um[fitted], n_blocks, max_misfit_db, left_out)
    fits = {"rms": _fit("rms", x, y_rms[fitted], w, b_rms[:, fitted], *common),
            "local": _fit("local", x, y_loc[fitted], w, b_loc[:, fitted], *common)}
    return GammaEstimate(
        statistic=statistic, ndim=a.ndim, shape=tuple(a.shape), spacing=Q_(dx, "um"),
        wavelengths=Q_(lam_um, "um"), fitted=fitted, below_resolution=below,
        contrast=np.where(np.isfinite(y_rms), 2.0 ** y_rms, 0.0),
        local_amplitude=np.where(np.isfinite(y_loc), 2.0 ** y_loc, 0.0),
        flatness=flat, n_valid=n.astype(int), fits=fits, resolution=resolution,
        n_blocks=n_blocks, n_boot=int(n_boot), seed=int(seed), margin=float(margin),
        max_misfit_db=float(max_misfit_db),
    )


@quantities(w="[length]")
def ladder_coverage(estimate: GammaEstimate, w: Quantity, n_levels: int) -> tuple:
    """(first level, last level, fraction) of the appendix ladder that the fitted bands reach.

    Level l is a feature of size w / 2**l, l = 0 .. n_levels (1084 um and six levels reach
    17 um). A compact feature of FWHM s is strongest in the band at FEATURE_WAVELENGTH[d] * s,
    and a band is about one octave wide, so the fitted bands cover the sizes from half an
    octave below the smallest to half an octave above the largest. The fraction is the
    overlap with [0, n_levels] in octaves; a map whose finest fitted band is coarser than
    level l says nothing about levels beyond l. Bands left out for the map's resolution do
    not count. (nan, nan, 0.0) when nothing is fitted."""
    rng = estimate.fitted_range
    if rng is None:
        return float("nan"), float("nan"), 0.0
    w_um = float(w.to("um").magnitude)
    size = np.asarray(rng.magnitude, dtype=float) / FEATURE_WAVELENGTH[estimate.ndim]
    first = float(np.log2(w_um / size[1]) - 0.5)
    last = float(np.log2(w_um / size[0]) + 0.5)
    overlap = max(0.0, min(last, float(n_levels)) - max(first, 0.0))
    return first, last, overlap / float(n_levels)


# --- command line ---------------------------------------------------------------------------

DEFAULT_GAMMA_FILE = (Path(__file__).resolve().parents[3] / "data" / "derived"
                      / "gamma_estimate.json")
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 2


def load_map(path: Path, key: str | None = None) -> np.ndarray:
    """A 1-D or 2-D array from .npy, .npz (``key`` unless it holds one array) or delimited text
    (.csv comma, .tsv tab, anything else whitespace). Never unpickles."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        a = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            names = list(z.keys())
            if key is None and len(names) != 1:
                raise ValueError(f"{path.name} holds {names}; pick one with --key")
            a = z[key if key is not None else names[0]]
    else:
        a = np.loadtxt(path, delimiter={".csv": ",", ".tsv": "\t"}.get(suffix), ndmin=1)
    a = np.squeeze(np.asarray(a))
    if a.ndim not in (1, 2):
        raise ValueError(f"{path.name} is {a.ndim}-dimensional; a profile or a map is needed")
    return a


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_measured(gamma_file: Path, estimate: GammaEstimate, provenance: dict) -> None:
    """Fill ``measured_from_spectrum`` and its provenance in the gamma file, leaving every
    other key as it is. Refuses a refused estimate and a gamma outside (0, 1] (the ladder's
    domain)."""
    g = estimate.scalar()
    if not 0.0 < g <= 1.0:
        raise ValueError(f"gamma = {g:.4f} is outside (0, 1]: contrast grows towards fine "
                         "scales, which the level ladder cannot represent")
    gamma_file = Path(gamma_file)
    doc = json.loads(gamma_file.read_text(encoding="utf-8"))
    doc["measured_from_spectrum"] = g
    doc["measured_from_spectrum_provenance"] = provenance
    doc["updated"] = date.today().isoformat()
    gamma_file.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m asterism.metrics.gamma",
        description="Contrast decay per octave (gamma) of a 1-D profile or 2-D map, with a "
                    "block-bootstrap interval; refuses a number when the scaling is not a power "
                    "law. Exit codes: 0 estimate, 2 refused, 1 error.")
    p.add_argument("map", type=Path, help=".npy, .npz or delimited text; 1-D or 2-D")
    p.add_argument("--spacing-um", type=float, required=True, help="pixel pitch, micrometres")
    p.add_argument("--resolution-um", type=float,
                   help="the map's own resolution (PSF FWHM or averaging-window diameter); bands "
                        f"shorter than {RESOLUTION_WAVELENGTHS:g} of it are not fitted. "
                        "Required by --write")
    p.add_argument("--key", help="array name inside an .npz")
    p.add_argument("--statistic", choices=STATISTICS, default="rms",
                   help="rms: band RMS, what a power spectrum gives (default); local: energy-"
                        "weighted amplitude, insensitive to how much of the map is empty")
    p.add_argument("--lambda-min-um", type=float, help="shortest wavelength to fit")
    p.add_argument("--lambda-max-um", type=float, help="longest wavelength to fit")
    p.add_argument("--finest-um", type=float,
                   help="centre of the finest band (default 4 pixels; a multiple of 4 pixels)")
    p.add_argument("--margin", type=float, default=MARGIN_WAVELENGTHS,
                   help="wavelengths dropped at each border, per band (default %(default)s)")
    p.add_argument("--max-misfit-db", type=float, default=MAX_MISFIT_DB,
                   help="tolerated departure of a band from the power law (default %(default)s)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--w-um", type=float, default=1084.0,
                   help="two-way width the ladder starts from (default: E1, patch point)")
    p.add_argument("--levels", type=int, default=6, help="ladder depth to compare the range with")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.add_argument("--write", action="store_true",
                   help="fill measured_from_spectrum (with provenance) in the gamma file")
    p.add_argument("--source", help="where the map comes from (citation, DOI); needed by --write")
    p.add_argument("--partial-ok", action="store_true",
                   help="with --write: record a value whose fitted range does not span the ladder")
    p.add_argument("--gamma-file", type=Path, default=DEFAULT_GAMMA_FILE)
    return p


def main(argv: list | None = None) -> int:
    """``python -m asterism.metrics.gamma MAP --spacing-um S [...]``: print the per-scale table,
    the estimate with its interval and fitted range (or the refusal with its misfit), and how
    much of the ladder w / 2**l the fitted range reaches. Only ``--write`` touches the gamma
    file, and only with a ``--source``, a ``--resolution-um``, an accepted estimate in (0, 1],
    and either full ladder coverage or ``--partial-ok``."""
    args = _parser().parse_args(argv)
    ranged = args.lambda_min_um is not None or args.lambda_max_um is not None
    try:
        est = estimate_gamma(
            load_map(args.map, args.key), Q_(args.spacing_um, "um"),
            fit_range=((Q_(args.lambda_min_um or 0.0, "um"),
                        Q_(args.lambda_max_um if args.lambda_max_um is not None else np.inf, "um"))
                       if ranged else None),
            resolution=None if args.resolution_um is None else Q_(args.resolution_um, "um"),
            statistic=args.statistic,
            min_wavelength=None if args.finest_um is None else Q_(args.finest_um, "um"),
            margin=args.margin, max_misfit_db=args.max_misfit_db, n_boot=args.n_boot,
            seed=args.seed)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR
    first, last, frac = ladder_coverage(est, Q_(args.w_um, "um"), args.levels)
    ladder = (f"ladder w / 2**l, w = {args.w_um:g} um, l = 0..{args.levels} (down to "
              f"{args.w_um / 2.0 ** args.levels:.1f} um): the fitted bands ")
    if frac > 0:
        ladder += (f"reach levels {max(first, 0.0):.1f}-{min(last, float(args.levels)):.1f}, "
                   f"{100 * frac:.0f} % of it, and say nothing about the rest")
    else:
        ladder += "reach none of it"
    if args.resolution_um is None:
        ladder += " (no --resolution-um: bands the map does not resolve are counted)"
    summary = est.as_dict()
    summary["ladder"] = {"w_um": args.w_um, "levels": args.levels, "first_level": first,
                         "last_level": last, "fraction_reached": frac}
    print(json.dumps(summary, indent=2) if args.json else est.report() + "\n" + ladder)
    if est.refused:
        if args.write:
            print("not written: the estimate was refused", file=sys.stderr)
        return EXIT_REFUSED
    if not args.write:
        return EXIT_OK
    why = None
    if not args.source:
        why = "--write needs --source (where the map comes from)"
    elif args.resolution_um is None:
        why = ("--write needs --resolution-um (the map's own resolution): bands below it "
               "measure the instrument that made the map")
    elif frac < 1.0 - 1e-9 and not args.partial_ok:
        why = (f"the fitted bands reach {100 * frac:.0f} % of the ladder, and a value in the "
               "gamma file unlocks claims at every level. Pass --partial-ok to record it anyway "
               "(the provenance carries the range)")
    if why is None:
        from .. import __version__
        keys = ("statistic", "ndim", "shape", "spacing_um", "resolution_um", "ci95",
                "fitted_wavelength_um", "n_scales_fitted", "misfit_db", "hurst", "codimension",
                "gamma_rms", "gamma_local", "n_blocks", "n_boot", "seed", "ladder")
        provenance = {
            "source": args.source, "file": args.map.name, "sha256": _sha256(args.map),
            "estimated_on": date.today().isoformat(), "asterism_version": __version__,
            "command": "python -m asterism.metrics.gamma " + " ".join(
                str(v) for v in (argv if argv is not None else sys.argv[1:])),
            **{k: summary[k] for k in keys},
        }
        try:
            write_measured(args.gamma_file, est, provenance)
        except (OSError, ValueError) as e:
            why = str(e)
    if why is not None:
        print(f"not written: {why}", file=sys.stderr)
        return EXIT_ERROR
    print(f"wrote measured_from_spectrum = {est.gamma:.4f} to {args.gamma_file}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
