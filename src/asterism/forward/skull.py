"""Skull phase screen: per-element uniform phase + log-normal gain, per patch.

Spatially varying across isoplanatic patches so that a single global
correction cannot succeed (spec 2.4). Applied as diag(g_tx) Y diag(g_rx) on
each patch -- which is exactly why it annihilates in rank (E.7) yet still has
to be solved per patch for amplitude recovery, and why the calibration
burden scales with patch count (D.5).
"""

from __future__ import annotations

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


def two_way_loss_db(thickness_mm: float, f_mhz: float) -> float:
    """D.3: two-way skull loss, 24.0 dB at 2.5 mm / 2 MHz, scaling as f**1.1 and
    linearly in thickness. Reproduces every D.3 row within 0.1 dB
    (4.0 mm / 1.5 MHz -> 28.0; 6.5 mm / 1.0 MHz -> 29.1). Reporting only.
    """
    return 24.0 * (f_mhz / 2.0) ** SKULL_LOSS_EXPONENT * (thickness_mm / 2.5)
