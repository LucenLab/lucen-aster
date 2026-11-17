"""Measured versions of the two E.7 numbers the ledger quotes (E0 judges them).

rank-1        a point source through a phase screen with arbitrary element gains has a
              Tx-Rx matrix of rank one: s2 / s1 at the roundoff floor.
phase dilution  an INCOHERENT phase error, independent on every transmit-receive pair, is
              averaged over the pairs before it reaches a matched filter: its variance falls
              by the number of pairs that carry the energy -- (M-1)(Q-1) in the appendix,
              42.1 dB at 128 x 128.
"""

from __future__ import annotations

import numpy as np


def rank_ratio(Y: np.ndarray) -> float:
    """s2 / s1 of a Tx-Rx matrix: zero for an exactly rank-one matrix."""
    s = np.linalg.svd(np.asarray(Y), compute_uv=False)
    return float(s[1] / s[0])


def phase_dilution_db(Y: np.ndarray, phase_sigma_rad: float, n_draws: int, rng: np.random.Generator,
                      *, chunk: int = 256) -> tuple:
    """(dilution in dB, 95 % interval) of an incoherent per-pair phase error at a matched filter.

    Each draw multiplies every entry of ``Y`` by exp(i phi), phi ~ N(0, sigma^2) independent per
    (m, q) pair, and reads the phase of the matched-filter output <u0, Y'>, u0 = Y / ||Y||. The
    dilution is the per-pair phase variance over the variance of that phase, 10 log10. For
    entries of equal modulus it is M Q exactly; unequal moduli (spreading, obliquity, element
    gains) lower it. The interval is the chi-square spread of a variance from ``n_draws``.
    """
    y = np.asarray(Y).reshape(-1)
    weight = np.abs(y) ** 2 / float(np.vdot(y, y).real)          # <u0, y'> = sum_k weight_k exp(i phi_k) * ||y||
    out = np.empty(int(n_draws))
    done = 0
    while done < out.size:
        n = min(int(chunk), out.size - done)
        phi = rng.normal(0.0, float(phase_sigma_rad), size=(n, y.size))
        out[done:done + n] = np.angle(np.exp(1j * phi) @ weight)
        done += n
    var = float(np.mean(out**2))
    dilution = float(10.0 * np.log10(phase_sigma_rad**2 / var))
    rel = 1.96 * np.sqrt(2.0 / out.size)
    return dilution, (float(dilution - 10.0 * np.log10(1.0 + rel)), float(dilution - 10.0 * np.log10(1.0 - rel)))
