"""Probe: E26's reference bound through a different quadrature and a different code path.

E26 computes the bound of a border from forward/border2d.py: a strip at 25 um across, the body
and the along-direction at 100 um, the null built on the 100 um patch operator, everything in
the border's row space. This probe computes the same bound at full size the slow way:

    Operator2D.response on a UNIFORM 50 um grid over the whole 20 x 20 mm patch (the rise sampled
    at 50 um, the 1-D operator's own rule), the null built on that grid, metrics/crb_real on the
    (M, Q) matrices themselves.

Ungained geometry, the reference cell of the config (L = 10 mm, 50 um transition, 48.3 dB per
resolution cell). The tolerance was fixed before the first run: the two bounds agree within 1 %.
It needs about 1 GB (a 328 MB steering table and its copies) and about a minute.

    python experiments/probes/border_crosscheck_probe.py

Measured 2026-11-17 (128 elements, layout seed 0): raw K 6.1e-4, dK/de 3.1e-4, nulled K 2.2e-3
(relative, in norm); the bound 1.0467 against 1.0468 um with the phase unknown, 9e-5 apart
(8e-5 with everything known, 9e-5 with the phase known).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from asterism.estimator import whiten2d                                    # noqa: E402
from asterism.estimator.whiten import from_clutter_basis                   # noqa: E402
from asterism.forward.operator2d import Operator2D                         # noqa: E402
from asterism.geometry.na import k_max                                     # noqa: E402
from asterism.metrics.crb_real import amplitude_directions, crb_real_std  # noqa: E402
from asterism.units import Q_, amplitude_ratio_from_db                     # noqa: E402
from experiments import border_seed                                        # noqa: E402
from experiments.registry import resolve_config                            # noqa: E402

TOLERANCE = 0.01
CASES = ("all_known", "known", "unknown")


def _bounds(d: np.ndarray, t: np.ndarray, sigma: float) -> dict:
    out = {"all_known": float(crb_real_std(d, sigma).magnitude)}
    out.update({ph: float(crb_real_std(d, sigma, amplitude_directions(t, ph)).magnitude) for ph in ("known", "unknown")})
    return out


def main() -> int:
    cfg = resolve_config(ROOT / "configs" / "experiments" / "E26_border_precision.yaml")
    cfg.pop("sweep")
    b = cfg["border"]
    geo = border_seed.geometry(cfg)
    h, rho = float(b["height_nm"]), float(amplitude_ratio_from_db(float(cfg["noise"]["rho_agg_db"])))
    sig_t, length, width = float(b["transition_um"]), 1000.0 * float(b["length_mm"]), 1000.0 * float(b["width_mm"])

    # A: the experiment's path
    bop = border_seed.border_for(cfg, geo)
    W100 = from_clutter_basis(geo["basis_raw"], geo["patch"].shape, geo["n_signal"])
    space = bop.row_space(W100)
    sigma_a = h * float(np.linalg.norm(W100.apply_model(geo["cell_raw"]))) / rho
    t_a = space.template(0.0)
    A = _bounds(h * space.dtemplate(0.0), t_a, sigma_a)

    # B: a uniform 50 um grid over the patch
    ap, lam, z = geo["aperture"], geo["lam"], geo["z"]
    half = 1000.0 * float(cfg["scene"]["roi_mm"]) / 2
    op = Operator2D(ap, ap, lam, z, Q_([[-half, half], [-half, half]], "um"), spacing=Q_(50.0, "um"))
    W50 = whiten2d.build_whitener(op, geo["k_c"], k_max(lam, geo["na"]))
    xb, yc = geo["centre_um"]
    x, y = op.grid[:, 0] - xb, op.grid[:, 1] - yc
    inside = (x < width) & (np.abs(y) < length / 2)
    u = x / sig_t
    K = op.response(np.where(inside, 0.5 * (1.0 + erf(u / np.sqrt(2.0))), 0.0))
    dK = op.response(np.where(inside, -np.exp(-0.5 * u**2) / (np.sqrt(2 * np.pi) * sig_t), 0.0))
    t_b = W50.apply_model(K).reshape(-1)
    sigma_b = h * float(np.linalg.norm(W50.apply_model(geo["cell_raw"]))) / rho
    B = _bounds(h * W50.apply_model(dK).reshape(-1), t_b, sigma_b)

    K_a = bop.K(Q_(0.0, "um"))
    print(f"border {length / 1000:g} mm, transition {sig_t:g} um, {bop.n_nodes} nodes in {1 + bop.n_strip} rows against "
          f"{op.n_nodes} nodes on the uniform grid; null modes {W100.n_clutter_modes} and {W50.n_clutter_modes}")
    print(f"raw K        ||A - B|| / ||B|| = {np.linalg.norm(K_a - K) / np.linalg.norm(K):.2e}")
    print(f"raw dK/de    ||A - B|| / ||B|| = {np.linalg.norm(bop.dK_de(Q_(0.0, 'um')) - dK) / np.linalg.norm(dK):.2e}")
    print(f"nulled K     ||A - B|| / ||B|| = {np.linalg.norm(space.lift(t_a).reshape(-1) - t_b) / np.linalg.norm(t_b):.2e}")
    worst = 0.0
    for k in CASES:
        worst = max(worst, abs(A[k] / B[k] - 1.0))
        print(f"bound, amplitude {k:9s}: row space {A[k]:.5f} um, uniform grid {B[k]:.5f} um, ratio - 1 = {A[k] / B[k] - 1:+.2e}")
    print(f"worst {worst:.2e}; tolerance {TOLERANCE:g}: {'agree' if worst <= TOLERANCE else 'DISAGREE'}")
    return 0 if worst <= TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main())
