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

from ..units import Quantity, quantities

_DB_PER_NEPER = 20.0 * np.log10(np.e)   # amplitude dB per unit of ln(rho)


def db_per_octave(gamma: float, p: int = 1, conditioning_term: bool = True) -> float:
    """Amplitude dB of aggregate SNR bought per octave of peeling depth."""
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1]; got {gamma}")
    if isinstance(p, bool) or p < 1:
        raise ValueError(f"p must be an integer >= 1; got {p!r} (pass conditioning_term by keyword)")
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


def _rho50(p: np.ndarray, rho: np.ndarray) -> float:
    """First upward crossing of 0.5 by linear interpolation; nan if none inside the range."""
    for i in range(1, p.size):
        if p[i - 1] < 0.5 <= p[i]:
            return float(rho[i - 1] + (0.5 - p[i - 1]) / (p[i] - p[i - 1]) * (rho[i] - rho[i - 1]))
    return float("nan")


MIN_CROSSINGS = 3      # fewer 50 % crossings than this and the rate is inconclusive, not a number


def _slope(x: np.ndarray, y: np.ndarray, min_points: int = 2) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < min_points or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return float("nan")
    return float(np.polyfit(x[m], y[m], 1)[0])


def discovery_curve(ell_realised_by_seed, rho_agg_db, n_levels: int | None = None,
                    n_boot: int = 2000, seed: int = 0) -> dict:
    """Discovery probability per level vs rho, the 50 % transitions with bootstrap CIs, and
    the fitted dB per level (E3).

    ``ell_realised_by_seed`` is (n_rho, n_seeds). P_l(rho) = mean(ell >= l). The primary
    dB-per-level is the OLS slope of rho50(l) on l over the levels with a crossing inside
    the sweep -- immune to ladder saturation. The secondary is 1 / slope of mean(ell) on
    rho over unsaturated cells. Both carry a seed-bootstrap 95 % CI.
    """
    ell = np.asarray(ell_realised_by_seed, dtype=float)
    rho = np.asarray(rho_agg_db, dtype=float)
    if ell.ndim != 2 or ell.shape[0] != rho.size:
        raise ValueError("ell must be (n_rho, n_seeds) matching rho")
    order = np.argsort(rho)
    rho, ell = rho[order], ell[order]
    n_rho, n_seeds = ell.shape
    L = int(n_levels) if n_levels else max(int(np.nanmax(ell)), 1)
    levels = np.arange(1, L + 1)

    def curves(e):
        p = np.stack([(e >= l).mean(axis=1) for l in levels], axis=0)          # (L, n_rho)  # noqa: E741
        r50 = np.array([_rho50(p[i], rho) for i in range(L)])
        primary = _slope(levels.astype(float), r50, min_points=MIN_CROSSINGS)
        mean_ell = e.mean(axis=1)
        unsat = (mean_ell > 0.5) & (mean_ell < L - 0.5)
        s = _slope(rho[unsat], mean_ell[unsat]) if unsat.sum() >= 2 else float("nan")
        secondary = float(1.0 / s) if np.isfinite(s) and s > 0 else float("nan")
        return p, r50, primary, secondary

    p, r50, primary, secondary = curves(ell)
    rng = np.random.default_rng(seed)
    b50, bp, bs = [], [], []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n_seeds, size=n_seeds)
        _, r, pr, se = curves(ell[:, idx])
        b50.append(r)
        bp.append(pr)
        bs.append(se)
    b50 = np.array(b50)

    def ci(a):
        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a.size else [float("nan")] * 2

    return {
        "levels": levels.tolist(),
        "rho_db": rho.tolist(),
        "p_discovery": p.tolist(),
        "mean_ell": ell.mean(axis=1).tolist(),
        "rho50_db": r50.tolist(),
        "rho50_ci95": [ci(b50[:, i]) for i in range(L)],
        "db_per_level": primary,
        "db_per_level_ci95": ci(bp),
        "n_crossings": int(np.isfinite(r50).sum()),
        "inconclusive": not np.isfinite(primary),
        "db_per_level_secondary": secondary,
        "db_per_level_secondary_ci95": ci(bs),
        "n_seeds": int(n_seeds),
        "n_boot": int(n_boot),
    }
