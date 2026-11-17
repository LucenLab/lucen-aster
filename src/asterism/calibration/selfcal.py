"""Self-calibration of the screen on the clutter itself.

The clutter is the strongest thing in the data (2,700 times the level-0 source in amplitude at
the patch operating point) and it has a known structure: it is band-limited, so through the
TRUE screen it lies in the span of the band's mode responses. Through a screen that is off by
per-element factors (1 + e), g_true = g_est (1 + e), it does not:

    Y_c = diag(1 + e_tx) Y~_c diag(1 + e_rx),      Y~_c in span(B_est)

so what comes through the estimator's null is, to first order,

    Pi_perp Y  ~=  Pi_perp [ diag(e_tx) Y~_c + Y~_c diag(e_rx) ]  +  sources  +  noise

which is LINEAR in e, with a design the data supply themselves: Y~_c is estimated by B B^H Y,
and its rows and columns, each in its own row or column (whiten.gain_directions), are the
M + Q regressors. ``extend_with_leak`` puts those regressors into the null: that removes the
first-order leak without knowing e, costs a little signal, and leaves the O(e^2) term (20 dB
above the noise at eps_cal = 1e-2, 72 dB: the false features that case still had). Here e is
SOLVED instead, the estimator's gains are corrected, the null is rebuilt, and the step is
repeated: a Gauss-Newton iteration on "the data's dominant component is band-limited through
the model". No pilot is involved and no source has to be found first.

The solve is shrunk, not plain least squares. In the singular basis of the design, direction k
is observed as c_k = s_k e_k + n_k, where n is everything else in the null (sources, noise),
of size sigma_r per direction. A plain solve returns c_k / s_k: along a direction the clutter
barely senses (the s_k span six decades) that is n_k / s_k, a "correction" far larger than any
real error -- measured, a PERFECT screen was moved by 3e-3. With e taken as Gaussian of
variance eps^2 per direction the best estimate is

    e_k = c_k s_k / (s_k^2 + sigma_r^2 / eps^2)

which is the plain solve where s_k eps >> sigma_r and zero where the clutter has nothing to
say. sigma_r comes from what the regressors cannot explain, eps^2 from the well-observed
directions themselves (their mean |c_k / s_k|^2 less the noise in it), so a screen with no
error is recognised as one and left alone.

What it cannot see: an error whose regressors stay inside the clutter span leaks nothing, has
s_k = 0, and is not moved. The clearest example is the gauge (c g_tx, g_rx / c), which changes
no model matrix at all. Such an error still mis-models the sources, but it is the leak, not the
source model, that was binding (E9_eps_floor: 0.07 um from the source model at 1.9e-3 against
33 um through the null).

What biases it: the sources. They are in the null too, and the regressors explain a little of
them; the corrected screen then leaks an image of the sources, some 30-45 dB under the
brightest. One leak-projection step after the self-calibration removes that image (it is first
order in the remaining error), and that pair is the recipe: experiments/ladder.py::estimate.

What it assumes: that the clutter IS band-limited the way the null says, and that one gain per
element describes the screen over the whole ROI. If the null's modes are wrong for the clutter
(another period, another band limit) the misfit goes into the gains.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from ..estimator.whiten import build_whitener, gain_directions

WELL_OBSERVED = 0.25        # the share of directions, by singular value, that eps^2 is estimated from
RANK_REL = 1e-12            # directions below this relative singular value are not directions at all


@dataclass
class SelfCal:
    operator: object                 # the estimator's operator with the corrected gains
    whitener: object                 # the null rebuilt from it
    leak_rel: list = field(default_factory=list)      # ||Pi_perp Y|| / ||Y|| before each step, and after the last
    step_rms: list = field(default_factory=list)      # rms of the correction e applied at each step
    eps_prior: list = field(default_factory=list)     # the error scale eps each step inferred from its well-observed directions


def _scaled(operator, e_tx: np.ndarray, e_rx: np.ndarray):
    """``operator`` with its gains multiplied by (1 + e) per element: the base gains of a mode
    field or of the constant screen, and the samples of a field interpolated from pilots. That
    last field is the splines through its samples and ignores its base gains, so scaling the base
    alone changed nothing (the defect up to 0.4.0; E10 c83435116b61, five-pilot cells)."""
    g = operator.gains
    if g is None:
        return operator.with_gains(1.0 + e_tx, 1.0 + e_rx)
    if g.samples is not None:
        x_p, g_tx_p, g_rx_p = g.samples
        return operator.with_gains(type(g).from_samples(x_p, g_tx_p * (1.0 + e_tx)[None, :], g_rx_p * (1.0 + e_rx)[None, :]))
    return operator.with_gains(dataclasses.replace(g, base_tx=g.base_tx * (1.0 + e_tx), base_rx=g.base_rx * (1.0 + e_rx)))


def shrunk_solve(D: np.ndarray, r: np.ndarray) -> tuple:
    """(e, eps): the empirical-Bayes estimate of e in r = D e + n (module docstring) and the
    error scale it inferred. ``eps`` = 0 returns e = 0: nothing in the well-observed directions
    stands above what the regressors cannot explain."""
    U, s, Vh = np.linalg.svd(D, full_matrices=False)
    keep = s > RANK_REL * s[0] if s.size and s[0] > 0 else np.zeros(s.shape, dtype=bool)
    U, s, Vh = U[:, keep], s[keep], Vh[keep]
    if not s.size:
        return np.zeros(D.shape[1], dtype=complex), 0.0
    c = U.conj().T @ r
    rest = r - U @ c
    sigma2 = float(np.real(np.vdot(rest, rest))) / max(r.size - s.size, 1)       # per complex direction
    top = slice(0, max(1, int(np.ceil(WELL_OBSERVED * s.size))))
    eps2 = float(np.mean(np.abs(c[top] / s[top]) ** 2 - sigma2 / s[top] ** 2))
    if not eps2 > 0:
        return np.zeros(D.shape[1], dtype=complex), 0.0
    return Vh.conj().T @ (c * s / (s**2 + sigma2 / eps2)), float(np.sqrt(eps2))


def selfcal_on_clutter(Y: np.ndarray, operator, k_c, k_max, *, iterations: int = 3,
                       period_factor: float = 1.0) -> SelfCal:
    """Correct ``operator``'s per-element gains so that the clutter in ``Y`` falls into its own
    null (module docstring): ``iterations`` Gauss-Newton steps, each a shrunk solve."""
    Y = np.asarray(Y)
    M, Q = Y.shape
    v = Y.reshape(-1)
    op = operator
    W = build_whitener(op, k_c, k_max, period_factor)
    out = SelfCal(op, W)
    norm_y = float(np.linalg.norm(v))
    for _ in range(int(iterations)):
        r = W.apply(Y).reshape(-1)
        out.leak_rel.append(float(np.linalg.norm(r) / norm_y))
        clutter = (W.basis @ (W.basis_H @ v)).reshape(M, Q)        # the data's own clutter estimate
        D = gain_directions(clutter)
        D = D - W.basis @ (W.basis_H @ D)                           # through the same null as the data
        e, eps = shrunk_solve(D, r)
        out.step_rms.append(float(np.sqrt(np.mean(np.abs(e) ** 2))))
        out.eps_prior.append(eps)
        op = _scaled(op, e[:M], e[M:])
        W = build_whitener(op, k_c, k_max, period_factor)
    out.leak_rel.append(float(np.linalg.norm(W.apply(Y)) / norm_y))
    out.operator, out.whitener = op, W
    return out
