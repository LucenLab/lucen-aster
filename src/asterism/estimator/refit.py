"""Joint re-estimation of accepted features -- the amendment to Algorithm 1.

Algorithm 1 as written never revisits an accepted feature, so every fit is
biased by the sidelobes AND by the nulled ghosts of every other primitive:
the global-mode null spreads each source's k <= k_c energy over the whole
ROI, and that smooth ghost tilts every other fit (measured: 5.6 um for a
72 dB centroid, hundreds of um for an edge, which keeps 0.3-2 % of its
energy after the null). That is a bias ceiling, not a noise ceiling (spec 4.3).

Each source's ghost is part of its OWN nulled template Pi_perp K(theta_k), so
a joint least-squares fit of all accepted templates removes every ghost from
every other residual. Per pass: joint amplitudes (decode.decode), then each
feature is re-located on the residual with the others subtracted -- by an
evidence-map search within +-w (a +-2 dx bracket cannot reach a 300 um edge
miss), then the usual profile-likelihood polish -- and the amplitudes are
re-solved after every move. What remains is the ghost of sources not yet
discovered, which scales with the next undiscovered level.

The same function with the TRUE primitives as starting fits is E5's oracle
branch: the depth upper bound with positions known.

A SWITCH (configs/base.yaml estimator.refit), default off, so E5 reports both
branches and the appendix is corrected with evidence, not assertion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..forward.primitives import kind_of, position, width_of, with_amplitude
from ..metrics.crb import crb_position_std
from ..units import Q_, Quantity
from . import detect, fit
from .decode import decode, template


@dataclass
class RefitResult:
    fits: list
    residual: np.ndarray          # nulled residual after subtracting all refined templates
    amplitudes: np.ndarray
    passes: int
    max_shift_um: float
    shifts_um: list               # max shift per pass


_template = template        # one definition, shared with the decoder's basis (decode.py)


def joint_refit(Y, fits: list, operator, whitener, sigma: float, w: Quantity, *,
                max_passes: int = 5, grid: Quantity | None = None,
                width_nuisance: str = "none") -> RefitResult:
    """Refine all ``fits`` jointly against the ORIGINAL data ``Y``. Returns refined Fits with
    amplitudes from the final joint least squares, the joint residual, and the pass trace.

    ``width_nuisance="subspace"`` gives every blob / edge one more column in the joint fit, its
    nulled dK/dwidth, so the width direction is a free nuisance here exactly as in fit.py; its
    coefficient comes back as ``Fit.width_coeff``. ``"none"`` (default) adds no column."""
    r0 = whitener.apply(np.asarray(Y))
    rv = r0.reshape(-1)
    grid = Q_(operator.grid, "um") if grid is None else grid
    w_um = float(w.to("um").magnitude)
    thetas = [f.theta for f in fits]
    K = len(thetas)
    if K == 0:
        return RefitResult([], r0, np.zeros(0, dtype=complex), 0, 0.0, [])

    Phi = np.stack([_template(operator, whitener, t) for t in thetas], axis=1)
    # Sources whose template is degenerate in this null (absorbed by project_accepted_gains)
    # are frozen: they cannot be re-located and their column is dropped from the fit.
    raw2 = np.array([float(np.real(np.vdot(operator.K(operator.unit_amplitude(t)), operator.K(operator.unit_amplitude(t))))) for t in thetas])
    frozen = np.real(np.sum(np.abs(Phi) ** 2, axis=0)) < fit.DEGENERATE_REL * raw2
    active = [k for k in range(K) if not frozen[k]]
    Phi = Phi[:, active]
    n_act = len(active)

    def width_col(theta) -> np.ndarray:
        return whitener.apply_model(operator.dK_dwidth(operator.unit_amplitude(theta))).reshape(-1)

    # positions in ``active`` of the features that carry a width column (subspace mode only)
    wide = [kk for kk, k in enumerate(active) if width_nuisance == "subspace" and kind_of(thetas[k]) != "centroid"]
    N = np.stack([width_col(thetas[active[kk]]) for kk in wide], axis=1) if wide else None

    def solve() -> tuple:
        """(design, coefficients): the amplitudes first, then one width coefficient per ``wide`` feature."""
        D = Phi if N is None else np.concatenate([Phi, N], axis=1)
        return D, (decode(D, rv) if active else np.zeros(0, dtype=complex))

    def own(c: np.ndarray, kk: int) -> np.ndarray:
        """Feature kk's own fitted model: its amplitude column, plus its width column if it has one."""
        if kk not in wide:
            return c[kk] * Phi[:, kk]
        i = wide.index(kk)
        return c[kk] * Phi[:, kk] + c[n_act + i] * N[:, i]

    D, a = solve()
    new_fits = list(fits)
    shifts = []
    passes = 0
    for _ in range(int(max_passes)):
        passes += 1
        max_shift = 0.0
        for kk, k in enumerate(active):
            r_k = (rv - D @ a + own(a, kk)).reshape(r0.shape)      # others subtracted
            kind, width = kind_of(thetas[k]), width_of(thetas[k])
            x_k = float(position(thetas[k]).to("um").magnitude)
            em = detect.evidence_map(r_k, operator, whitener, grid, sigma, kind, width)
            window = np.abs(operator.grid - x_k) <= w_um
            if not window.any():
                continue
            j = int(np.argmax(np.where(window, em.values, -1.0)))
            cand = detect.Candidate(Q_(operator.grid[j], "um"), float(em.values[j]), kind, width, True, j)
            f = fit.profile_likelihood(r_k, cand, operator, whitener, sigma, width_nuisance=width_nuisance)
            if f.degenerate or not np.isfinite(f.score):
                continue
            x_new = float(position(f.theta).to("um").magnitude)
            max_shift = max(max_shift, abs(x_new - x_k))
            thetas[k] = f.theta
            new_fits[k] = f
            Phi[:, kk] = _template(operator, whitener, thetas[k])
            if kk in wide:
                N[:, wide.index(kk)] = width_col(thetas[k])
            D, a = solve()
        shifts.append(float(max_shift))
        crbs = [float(g.position_std.to("um").magnitude) for g in new_fits if np.isfinite(g.position_std.magnitude)]
        tol = max(0.1 * min(crbs) if crbs else 0.0, 1e-3 * w_um)
        if max_shift < tol:
            break

    D, a = solve()
    residual = (rv - D @ a).reshape(r0.shape) if active else r0.copy()
    out = list(fits)
    for kk, k in enumerate(active):
        theta_k = with_amplitude(thetas[k], a[kk])
        dK = whitener.apply_model(operator.dK_dx(theta_k))
        # Joint concentrated CRB: the source's own complex amplitude AND every other
        # source's amplitude (and width direction) are nuisances (off-axis, dK/dx is nearly
        # parallel to i*t_k -- the carrier phase -- so omitting t_k understates the bound
        # several-fold).
        std = crb_position_std(dK, sigma, nuisance_basis=D)
        score = fit.score_orthogonality(residual, dK)
        evidence = float(abs(a[kk]) * np.linalg.norm(Phi[:, kk]) / sigma)
        coeff = complex(a[n_act + wide.index(kk)]) if kk in wide else 0j
        out[k] = fit.Fit(theta=theta_k, position_std=std, loglik=float(evidence**2), converged=bool(score < 1e-6),
                         n_evaluations=new_fits[k].n_evaluations, score=float(score), evidence=evidence,
                         width_coeff=coeff)
    amps = np.zeros(K, dtype=complex)
    for kk, k in enumerate(active):
        amps[k] = a[kk]
    return RefitResult(out, residual, amps, passes, float(shifts[-1]) if shifts else 0.0, shifts)
