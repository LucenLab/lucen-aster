"""The octave law: the single equation every discovery-floor number rests on.

    ell_max = ln(rho) / [ (2p-1) ln 2 + ln(1/gamma) ]
    R_p     = max( w / 2**ell_max , L_indep )

rho is an AMPLITUDE SNR (units.py). Per octave the required amplitude SNR
multiplies by 2**(2p-1) / gamma: at p=1, gamma=0.5 that is 4x = 12.04 dB.

Two things to hold in mind when reading a number from here:

* C.3.2 justifies p=1 via BGY SRF-independence for an isolated feature,
  which would make the conditioning exponent 0 and the rate 6.02 dB/octave
  -- yet the formula keeps the ln 2 term (12.04). E3 measures which is
  right; both branches are exposed via ``conditioning_term``.
* gamma is assumed (0.5). Volume scaling of the source term gives
  0.125-0.354 (data/derived/gamma_estimate.json). Never quote R_p as a
  scalar without its gamma; report/claims.py refuses to.
"""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet
from ..units import Quantity, quantities

_DB_PER_NEPER = 20.0 * np.log10(np.e)   # amplitude dB per unit of ln(rho)


def db_per_octave(gamma: float, p: int = 1, conditioning_term: bool = True) -> float:
    """Amplitude dB of aggregate SNR bought per octave of peeling depth."""
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1]; got {gamma}")
    denom = (2 * p - 1) * np.log(2.0) * (1.0 if conditioning_term else 0.0) + np.log(1.0 / gamma)
    return float(_DB_PER_NEPER * denom)


def ell_max(rho_agg_db: float, gamma: float, p: int = 1, conditioning_term: bool = True) -> float:
    return float(rho_agg_db / db_per_octave(gamma, p, conditioning_term))


@quantities(w="[length]", l_indep="[length]")
def proxy_resolution(
    w: Quantity, rho_agg_db: float, gamma: float, l_indep: Quantity,
    p: int = 1, conditioning_term: bool = True,
) -> tuple:
    """(instrument floor w / 2**ell_max, R_p = max(instrument, biology))."""
    ell = ell_max(rho_agg_db, gamma, p, conditioning_term)
    inst = (w / 2.0**ell).to("um")
    return inst, max(inst, l_indep.to("um"))


@quantities(w="[length]", target="[length]")
def db_needed(w: Quantity, target: Quantity, gamma: float, p: int = 1, conditioning_term: bool = True) -> float:
    """Aggregate SNR (amplitude dB) needed to peel from w down to ``target``."""
    octaves = float(np.log2((w / target).to("dimensionless").magnitude))
    return max(octaves, 0.0) * db_per_octave(gamma, p, conditioning_term)


def discovery_curve(ell_realised_by_seed: np.ndarray, rho_agg_db: np.ndarray) -> dict:
    """Discovery probability per level vs rho; 50% transition with bootstrap CI (E3)."""
    raise NotBuiltYet("metrics.discovery.discovery_curve", step=3)
