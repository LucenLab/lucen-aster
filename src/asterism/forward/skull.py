"""Skull phase screen: per-element uniform phase + log-normal gain, per patch.

Spatially varying across isoplanatic patches so that a single global
correction cannot succeed (spec 2.4). Applied as diag(g_tx) Y diag(g_rx) on
each patch -- which is exactly why it annihilates in rank (E.7) yet still has
to be solved per patch for amplitude recovery, and why the calibration
burden scales with patch count (D.5).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from ..constants import SKULL_LOSS_EXPONENT
from .steering import apply_element_errors


@dataclass(frozen=True)
class PhaseScreen:
    gain_tx: np.ndarray   # (P, M) complex
    gain_rx: np.ndarray   # (P, Q) complex

    @property
    def n_patches(self) -> int:
        return int(self.gain_tx.shape[0])


def sample_screen(
    n_patches: int, n_tx: int, n_rx: int, gain_sigma: float, rng: np.random.Generator
) -> PhaseScreen:
    """Uniform phase on [0, 2pi), log-normal gain with log-std ``gain_sigma``."""

    def draw(n):
        phase = rng.uniform(0.0, 2 * np.pi, size=(n_patches, n))
        gain = rng.lognormal(0.0, gain_sigma, size=(n_patches, n))
        return gain * np.exp(1j * phase)

    return PhaseScreen(gain_tx=draw(n_tx), gain_rx=draw(n_rx))


def apply(screen: PhaseScreen, Y: np.ndarray, patch: int) -> np.ndarray:
    return apply_element_errors(Y, screen.gain_tx[patch], screen.gain_rx[patch])


@dataclass(frozen=True)
class GainField:
    """Per-element complex gains as smooth functions of the lateral source position.

    g_m(x) = g0_m * (1 + sum_{k=1..K} a_mk cos(theta_k) + b_mk sin(theta_k)),
    theta_k = 2 pi k (x - x0) / L. K = 0 is the flat screen of steps 2-3. A screen
    that JUMPS between isoplanatic patches makes K(x) discontinuous and breaks the
    profile likelihood; a smooth field is what the solver's per-patch estimates are
    samples of (:meth:`from_samples`, cubic interpolation).
    """

    base_tx: np.ndarray            # (M,) complex
    base_rx: np.ndarray            # (Q,) complex
    coef_tx: np.ndarray            # (M, K, 2) real: a, b
    coef_rx: np.ndarray            # (Q, K, 2)
    x0_um: float
    length_um: float
    samples: tuple | None = None   # (x_p, g_tx_p (P,M), g_rx_p (P,Q)) when built from samples

    @classmethod
    def constant(cls, g_tx, g_rx) -> "GainField":
        g_tx, g_rx = np.asarray(g_tx, dtype=complex), np.asarray(g_rx, dtype=complex)
        return cls(g_tx, g_rx, np.zeros((g_tx.size, 0, 2)), np.zeros((g_rx.size, 0, 2)), 0.0, 1.0)

    @classmethod
    def from_samples(cls, x_p_um, g_tx_p, g_rx_p) -> "GainField":
        """Cubic interpolation (real and imaginary parts) of per-patch gain estimates."""
        x = np.asarray(x_p_um, dtype=float)
        order = np.argsort(x)
        g_tx_p = np.asarray(g_tx_p, dtype=complex)[order]
        g_rx_p = np.asarray(g_rx_p, dtype=complex)[order]
        f = cls(g_tx_p.mean(axis=0), g_rx_p.mean(axis=0), np.zeros((g_tx_p.shape[1], 0, 2)),
                np.zeros((g_rx_p.shape[1], 0, 2)), float(x[order][0]), float(np.ptp(x) or 1.0),
                samples=(x[order], g_tx_p, g_rx_p))
        return f

    @property
    def n_modes(self) -> int:
        return int(self.coef_tx.shape[1])

    def _splines(self):
        from scipy.interpolate import CubicSpline
        x, g_tx_p, g_rx_p = self.samples
        if x.size < 2:
            return None
        kind = "not-a-knot" if x.size >= 4 else "natural"
        return (CubicSpline(x, g_tx_p.real, bc_type=kind), CubicSpline(x, g_tx_p.imag, bc_type=kind),
                CubicSpline(x, g_rx_p.real, bc_type=kind), CubicSpline(x, g_rx_p.imag, bc_type=kind))

    def _modulation(self, coef: np.ndarray, x: np.ndarray, derivative: bool) -> np.ndarray:
        """(n_elements, N) modulation 1 + sum_k (a cos + b sin), or its x-derivative."""
        n_el, K = coef.shape[0], coef.shape[1]
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.zeros((n_el, x.size)) if derivative else np.ones((n_el, x.size))
        for k in range(1, K + 1):
            w = 2 * np.pi * k / self.length_um
            th = w * (x - self.x0_um)
            a, b = coef[:, k - 1, 0][:, None], coef[:, k - 1, 1][:, None]
            out = out + (w * (-a * np.sin(th) + b * np.cos(th)) if derivative else a * np.cos(th) + b * np.sin(th))
        return out

    def on_grid(self, grid_um) -> tuple:
        """((M, N), (Q, N)) gains at every node."""
        x = np.atleast_1d(np.asarray(grid_um, dtype=float))
        if self.samples is not None:
            s = self._splines()
            if s is None:
                return (np.tile(self.base_tx[:, None], (1, x.size)), np.tile(self.base_rx[:, None], (1, x.size)))
            xc = np.clip(x, self.samples[0][0], self.samples[0][-1])
            return ((s[0](xc) + 1j * s[1](xc)).T, (s[2](xc) + 1j * s[3](xc)).T)
        return (self.base_tx[:, None] * self._modulation(self.coef_tx, x, False),
                self.base_rx[:, None] * self._modulation(self.coef_rx, x, False))

    def at(self, x_um: float) -> tuple:
        g_tx, g_rx = self.on_grid([float(x_um)])
        return g_tx[:, 0], g_rx[:, 0]

    def d_dx(self, x_um: float) -> tuple:
        """(dg_tx/dx (M,), dg_rx/dx (Q,)) per um. A field built from samples holds its outer
        values beyond the outer samples (:meth:`on_grid`), so its slope there is zero. Up to 0.5.0
        it returned the spline's slope at the outer sample: dK/dx then carried a gain slope that
        K did not have, for every source beyond the outer pilots (found by the mismatch track,
        tests/test_transfer.py)."""
        if self.samples is not None:
            s = self._splines()
            x0, x1 = self.samples[0][0], self.samples[0][-1]
            if s is None or not x0 <= float(x_um) <= x1:
                return np.zeros_like(self.base_tx), np.zeros_like(self.base_rx)
            xc = float(x_um)
            return (s[0](xc, 1) + 1j * s[1](xc, 1), s[2](xc, 1) + 1j * s[3](xc, 1))
        return (self.base_tx * self._modulation(self.coef_tx, [x_um], True)[:, 0],
                self.base_rx * self._modulation(self.coef_rx, [x_um], True)[:, 0])

    def perturbed(self, eps: float, e_tx: np.ndarray, e_rx: np.ndarray) -> "GainField":
        """The estimator's copy: base gains off by (1 + eps e) per element."""
        if self.samples is not None:
            x, g_tx_p, g_rx_p = self.samples
            return GainField.from_samples(x, g_tx_p * (1 + eps * e_tx)[None, :], g_rx_p * (1 + eps * e_rx)[None, :])
        return dataclasses.replace(self, base_tx=self.base_tx * (1 + eps * e_tx), base_rx=self.base_rx * (1 + eps * e_rx))


def sample_smooth_screen(
    n_tx: int, n_rx: int, gain_sigma: float, spatial_modes: int, spatial_rms: float,
    roi_um: tuple, rng: np.random.Generator,
) -> GainField:
    """Base gains exactly as :func:`sample_screen` (same draw order, so ``spatial_modes = 0``
    reproduces the flat screen bitwise), then K Fourier modes per element with total
    modulation rms ``spatial_rms`` over the ROI [x0, x1]."""
    base = sample_screen(1, n_tx, n_rx, gain_sigma, rng)
    K = int(spatial_modes)
    if K == 0:
        return GainField.constant(base.gain_tx[0], base.gain_rx[0])
    s = float(spatial_rms) / np.sqrt(K)
    coef_tx = rng.normal(0.0, s, size=(n_tx, K, 2))
    coef_rx = rng.normal(0.0, s, size=(n_rx, K, 2))
    x0, x1 = float(min(roi_um)), float(max(roi_um))
    return GainField(base.gain_tx[0], base.gain_rx[0], coef_tx, coef_rx, x0, x1 - x0)


def two_way_loss_db(thickness_mm: float, f_mhz: float) -> float:
    """D.3: two-way skull loss, 24.0 dB at 2.5 mm / 2 MHz, scaling as f**1.1 and
    linearly in thickness. Reproduces every D.3 row within 0.1 dB
    (4.0 mm / 1.5 MHz -> 28.0; 6.5 mm / 1.0 MHz -> 29.1). Reporting only.
    """
    return 24.0 * (f_mhz / 2.0) ** SKULL_LOSS_EXPONENT * (thickness_mm / 2.5)
