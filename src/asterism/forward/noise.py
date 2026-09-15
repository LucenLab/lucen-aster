"""Complex sensor noise, and the SNR definition every experiment uses.

sigma is derived from element count and integration time, not set by fiat
(spec 2.4) -- except that experiments sweep rho_agg directly, in which case
sigma is SOLVED from the definition below and the implied integration time is
recorded alongside it.

rho_agg (spec 2.5 -- read before writing any code) is a post-integration
matched-filter OUTPUT SNR:

    |<u0, Y_signal>| / sigma = rho_agg,   u0 = unit-norm NULLED model at level 0

It is NOT a Frobenius-norm ratio of the raw matrix; the two differ by about
sqrt(M*Q) = 42 dB at 128x128. It is an amplitude ratio quoted in 20*log10 dB
(units.py). Invariant 6: the measured value is within 0.2 dB of the
configured one, under that convention.
"""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet
from ..units import Quantity, amplitude_ratio_from_db, db_from_amplitude_ratio, quantities


def _mf_output(u0: np.ndarray, Y: np.ndarray) -> float:
    u = u0.reshape(-1)
    n = np.linalg.norm(u)
    if not np.isclose(n, 1.0, rtol=1e-9):
        raise ValueError(f"u0 must be unit-norm; ||u0|| = {n}")
    return float(abs(np.vdot(u, Y.reshape(-1))))


def sigma_for_rho_agg(u0: np.ndarray, Y_signal: np.ndarray, rho_agg_db: float) -> float:
    """Per-entry complex noise std that realises ``rho_agg_db`` -- the definition, inverted."""
    return _mf_output(u0, Y_signal) / float(amplitude_ratio_from_db(rho_agg_db))


def measured_rho_agg_db(u0: np.ndarray, Y_signal: np.ndarray, sigma: float) -> float:
    """The definition, forward. Invariant 6 compares this to the config."""
    return float(db_from_amplitude_ratio(_mf_output(u0, Y_signal) / sigma))


def sample(shape: tuple, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Circular complex Gaussian with E|n|**2 = sigma**2 per entry."""
    s = sigma / np.sqrt(2.0)
    return rng.normal(0.0, s, size=shape) + 1j * rng.normal(0.0, s, size=shape)


@quantities(integration="[time]", thermal_floor="[length]", block_duration="[time]")
def sigma_from_physics(
    n_elements: int, integration: Quantity, thermal_floor: Quantity, block_duration: Quantity
) -> float:
    """sigma from element count and integration time (spec 2.4); records implied rho."""
    raise NotBuiltYet("forward.noise.sigma_from_physics", step=2)
