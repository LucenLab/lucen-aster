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

Kind (0.4.0). The peel names a feature's kind by the largest evidence while other sources are
still in the residual. Off axis that is fragile: the nulled data are close to single-sideband
there, an edge and a blob then differ by a smooth spectral weighting and a constant phase the
complex amplitude absorbs (an edge 40 um away matches a 300 um blob to 99 % of its energy),
and a still-unpeeled source ten times that 1 % margin flips the choice. A wrong kind leaves a
residue (21 dB under a 68 dB blob) that the peel then fits with features that are not there.
With ``kinds`` given, the kind is therefore one more coordinate of the joint fit: each feature
is fitted as every kind on the residual with the others subtracted and changes kind when
another explains more energy by ``KIND_MARGIN``. The joint likelihood only rises, so the
kinds cannot cycle. Where two kinds are closer than the margin the feature keeps the kind it
has: the residue a wrong kind then leaves is under the margin too, far below the gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..forward.primitives import kind_of, position, width_of, with_amplitude
from ..metrics.crb import crb_position_std
from ..units import Q_, Quantity
from . import detect, fit
from .decode import decode, template

# A feature changes kind when the other kind raises the log-likelihood (explained energy over
# sigma^2) by more than this. With D the energy a wrong kind leaves behind, the difference
# between the right and the wrong kind is D +- sqrt(2 D): at the gate (D = 25 sigma^2, the
# smallest residue the peel would act on) the right swap is missed 0.4 % of the time, and a
# right kind is swapped away with probability below 1e-3 at any D.
KIND_MARGIN = 6.0
KIND_SCREEN = 0.9            # an alternative whose best on-grid evidence^2 is below this share of the
                             # current fit's energy cannot win after polishing (grid loss is < 1 %)


@dataclass
class RefitResult:
    fits: list
    residual: np.ndarray          # nulled residual after subtracting all refined templates
    amplitudes: np.ndarray
    passes: int
    max_shift_um: float
    shifts_um: list               # max shift per pass
    kind_swaps: list = field(default_factory=list)   # (feature index, old kind, new kind, gain in log-likelihood)


_template = template        # one definition, shared with the decoder's basis (decode.py)


def kind_penalty(kind: str, width_nuisance: str, shape: tuple, n_clutter: int) -> float:
    """What a kind pays for its parameters when kinds are compared. With the width held every
    kind has the same three (position, complex amplitude) and pays nothing. In subspace mode
    a blob or an edge carries one more complex coefficient: two real parameters, at the BIC
    rate the split guard uses (half a log of the number of real data per parameter)."""
    if width_nuisance != "subspace" or kind == "centroid":
        return 0.0
    return float(np.log(2.0 * (shape[0] * shape[1] - n_clutter)))


def joint_refit(Y, fits: list, operator, whitener, sigma: float, w: Quantity, *,
                max_passes: int = 5, grid: Quantity | None = None,
                width_nuisance: str = "none", kinds: tuple | None = None,
                widths: dict | None = None) -> RefitResult:
    """Refine all ``fits`` jointly against the ORIGINAL data ``Y``. Returns refined Fits with
    amplitudes from the final joint least squares, the joint residual, and the pass trace.

    ``width_nuisance="subspace"`` gives every blob / edge one more column in the joint fit, its
    nulled dK/dwidth, so the width direction is a free nuisance here exactly as in fit.py; its
    coefficient comes back as ``Fit.width_coeff``. ``"none"`` (default) adds no column.

    ``kinds`` (with ``widths`` for the extended ones) lets a feature change kind, see the
    module docstring; ``None`` (default, and the oracle branch) holds every kind."""
    r0 = whitener.apply(np.asarray(Y))
    rv = r0.reshape(-1)
    grid = Q_(operator.grid, "um") if grid is None else grid
    w_um = float(w.to("um").magnitude)
    widths = widths or {}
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

    def carries_width(theta) -> bool:
        return width_nuisance == "subspace" and kind_of(theta) != "centroid"

    # width columns by position in ``active`` (subspace mode only); a feature gains or loses
    # its column when it changes kind
    ncol = {kk: width_col(thetas[k]) for kk, k in enumerate(active) if carries_width(thetas[k])}

    def solve() -> tuple:
        """(design, coefficients, wide): the amplitudes first, then one width coefficient per
        feature in ``wide`` (their positions in ``active``, ascending)."""
        wide = sorted(ncol)
        D = Phi if not wide else np.concatenate([Phi, np.stack([ncol[kk] for kk in wide], axis=1)], axis=1)
        return D, (decode(D, rv) if active else np.zeros(0, dtype=complex)), wide

    def own(c: np.ndarray, kk: int, wide: list) -> np.ndarray:
        """Feature kk's own fitted model: its amplitude column, plus its width column if it has one."""
        if kk not in ncol:
            return c[kk] * Phi[:, kk]
        return c[kk] * Phi[:, kk] + c[n_act + wide.index(kk)] * ncol[kk]

    def candidate_as(r_k: np.ndarray, kind: str, width, x_k: float):
        """The best node of one ``kind`` on ``r_k`` within +-w of ``x_k``: (Candidate or None, its evidence)."""
        em = detect.evidence_map(r_k, operator, whitener, grid, sigma, kind, width)
        window = np.abs(operator.grid - x_k) <= w_um
        if not window.any():
            return None, 0.0
        j = int(np.argmax(np.where(window, em.values, -1.0)))
        peak = float(em.values[j])
        cand = detect.Candidate(Q_(operator.grid[j], "um"), peak, kind, width, True, j)
        return cand, peak

    D, a, wide = solve()
    new_fits = list(fits)
    shifts = []
    swaps = []
    passes = 0
    settled = False
    for _ in range(int(max_passes)):
        passes += 1
        max_shift = 0.0
        for kk, k in enumerate(active):
            r_k = (rv - D @ a + own(a, kk, wide)).reshape(r0.shape)      # others subtracted
            kind, width = kind_of(thetas[k]), width_of(thetas[k])
            x_k = float(position(thetas[k]).to("um").magnitude)
            cand, _ = candidate_as(r_k, kind, width, x_k)
            if cand is None:
                continue
            f = fit.profile_likelihood(r_k, cand, operator, whitener, sigma, width_nuisance=width_nuisance)
            if f.degenerate or not np.isfinite(f.score):
                continue
            if kinds is not None:
                # The same residual fitted as every other kind; the feature moves to the best
                # one that beats its present kind by the margin (penalties: kind_penalty).
                here = f.energy - kind_penalty(kind, width_nuisance, operator.shape, whitener.n_clutter_modes)
                best_gain = KIND_MARGIN
                for other in kinds:
                    if other == kind:
                        continue
                    c2, peak = candidate_as(r_k, other, widths.get(other), x_k)
                    if c2 is None or peak**2 < KIND_SCREEN * f.energy:
                        continue
                    f2 = fit.profile_likelihood(r_k, c2, operator, whitener, sigma, width_nuisance=width_nuisance)
                    if f2.degenerate or not np.isfinite(f2.score):
                        continue
                    gain = (f2.energy - kind_penalty(other, width_nuisance, operator.shape, whitener.n_clutter_modes)) - here
                    if gain > best_gain:
                        best_gain, f_best = gain, f2
                if best_gain > KIND_MARGIN:
                    swaps.append((int(k), kind, kind_of(f_best.theta), float(best_gain)))
                    f = f_best
            x_new = float(position(f.theta).to("um").magnitude)
            max_shift = max(max_shift, abs(x_new - x_k))
            thetas[k] = f.theta
            new_fits[k] = f
            Phi[:, kk] = _template(operator, whitener, thetas[k])
            if carries_width(thetas[k]):
                ncol[kk] = width_col(thetas[k])
            else:
                ncol.pop(kk, None)
            D, a, wide = solve()
        shifts.append(float(max_shift))
        crbs = [float(g.position_std.to("um").magnitude) for g in new_fits if np.isfinite(g.position_std.magnitude)]
        tol = max(0.1 * min(crbs) if crbs else 0.0, 1e-3 * w_um)
        if max_shift < tol:
            settled = True
            break

    D, a, wide = solve()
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
        coeff = complex(a[n_act + wide.index(kk)]) if kk in ncol else 0j
        # converged: the passes stopped because no feature moved by more than the tolerance
        # (a tenth of the smallest CRB). The joint score is recorded but is not the stopping
        # rule: at 0.1 CRB it sits near 1e-6 and used to flag settled fits as unconverged.
        out[k] = fit.Fit(theta=theta_k, position_std=std, loglik=float(evidence**2), converged=settled,
                         n_evaluations=new_fits[k].n_evaluations, score=float(score), evidence=evidence,
                         width_coeff=coeff)
    amps = np.zeros(K, dtype=complex)
    for kk, k in enumerate(active):
        amps[k] = a[kk]
    return RefitResult(out, residual, amps, passes, float(shifts[-1]) if shifts else 0.0, shifts, swaps)
