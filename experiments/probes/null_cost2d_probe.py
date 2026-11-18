"""Probe, run AFTER E14_null_cost_2d: how to read its patch-averaged null cost.

Exploratory -- nothing here was fixed in advance and nothing here judges a claim. Two
questions about the loss map of experiments/null_cost2d.py, at the 2-D operating point with a
200 um quadrature (the E14 arm shows 200 and 100 um agree to 1e-3 dB):

1. Which null directions carry the cost? Singular values of the clutter responses, and the
   patch-mean / on-axis / corner / edge-middle cost when only the directions above a relative
   threshold are nulled. (One aperture layout.)

2. Is the cost an artefact of the clutter field ending sharply at the patch boundary? The
   band modes are multiplied by a raised-cosine taper over the outer t mm of the patch
   before they are pushed through the operator (t = 0 is the harness's field), and the loss
   map is measured as in E14. (``--draws`` layouts.)

    python experiments/probes/null_cost2d_probe.py                    # the 20 mm patch, ~1 min
    python experiments/probes/null_cost2d_probe.py --patch 20 40      # ~15 min

What it showed on 2026-11-17 is in docs/design/two_d_design.md, section 7.6.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from asterism.estimator.whiten import from_clutter_basis                               # noqa: E402
from asterism.estimator.whiten2d import clutter_basis, signal_mode_count               # noqa: E402
from asterism.forward.clutter2d import band_modes                                      # noqa: E402
from asterism.geometry.na import k_max                                                 # noqa: E402
from asterism.units import Q_                                                          # noqa: E402
from experiments.forward_data2d import acoustics, build_aperture, operator_for         # noqa: E402
from experiments.null_cost2d import cost_db, loss_fraction, point_loss_fraction        # noqa: E402
from experiments.registry import resolve_config                                        # noqa: E402

THRESHOLDS = (0.3, 0.1, 1e-2, 1e-3, 1e-5, 1e-10)
TAPERS_MM = (0.0, 1.0, 2.0, 4.0)


def taper_1d(x: np.ndarray, half: float, width: float) -> np.ndarray:
    """1 inside, a raised cosine to 0 over the outer ``width`` um of [-half, half]."""
    if width <= 0:
        return np.ones_like(x)
    d = (half - np.abs(x)) / width
    return np.where(d >= 1, 1.0, 0.5 - 0.5 * np.cos(np.pi * np.clip(d, 0.0, 1.0)))


def directions(cfg: dict, lam, z, na, kc) -> None:
    op = operator_for(cfg, build_aperture(cfg, lam, z, na), lam, z)
    half = 500.0 * float(cfg["scene"]["roi_mm"])
    U, s, _ = np.linalg.svd(clutter_basis(Q_(op.grid, "um"), kc, op), full_matrices=False)
    print(f"  {s.size} clutter responses; singular values from 1 to {s[-1] / s[0]:.1e} of the largest "
          f"({int(np.sum(s > 0.1 * s[0]))} above 0.1, {int(np.sum(s > 1e-2 * s[0]))} above 0.01)")
    M, Q = op.shape
    Uk = U.conj().T.reshape(-1, M, Q)
    f = np.empty((op.n_nodes, s.size))
    for k in range(s.size):
        f[:, k] = np.abs(np.einsum("qj,qj->j", Uk[k].T @ op.A_tx, op.A_rx)) ** 2 / op.node_norm2
    points = {"on axis": (0.0, 0.0), "corner": (half, half), "edge middle": (half, 0.0)}
    E = {name: op.point_response(*p).reshape(-1) for name, p in points.items()}
    for thr in THRESHOLDS:
        keep = s > thr * s[0]
        at = {name: float(cost_db(np.sum(np.abs(U[:, keep].conj().T @ e) ** 2) / np.vdot(e, e).real)) for name, e in E.items()}
        print(f"  nulling the {int(keep.sum()):3d} directions above {thr:g}: patch mean {float(cost_db(f[:, keep].sum(axis=1).mean())):.3f} dB; "
              + "; ".join(f"{name} {v:.3f}" for name, v in at.items()))


def tapered(cfg: dict, lam, z, na, kc, draws: int) -> None:
    half = 500.0 * float(cfg["scene"]["roi_mm"])
    for width_mm in TAPERS_MM:
        rows = []
        for draw in range(draws):
            op = operator_for(cfg, build_aperture({**cfg, "array": {**cfg["array"], "layout_seed": draw}}, lam, z, na), lam, z)
            win = taper_1d(op.grid[:, 0], half, 1000.0 * width_mm) * taper_1d(op.grid[:, 1], half, 1000.0 * width_mm)
            modes = band_modes(Q_(op.grid_x, "um"), Q_(op.grid_y, "um"), kc)
            basis = np.stack([op.response(m * win).reshape(-1) for m in modes], axis=1)
            W = from_clutter_basis(basis, op.shape, n_signal_modes=signal_mode_count(op, k_max(lam, na)))
            f = loss_fraction(op, W)
            rows.append([float(cost_db(f.mean())), float(cost_db(point_loss_fraction(op, W, 0.0, 0.0))),
                         float(cost_db(point_loss_fraction(op, W, half, half))),
                         float(cost_db(point_loss_fraction(op, W, half, 0.0))), W.n_clutter_modes])
        m, sd = np.mean(rows, axis=0), np.std(rows, axis=0, ddof=1) if draws > 1 else np.full(5, np.nan)
        print(f"  taper {width_mm:g} mm ({m[4]:.0f} null directions, {draws} draws): patch mean {m[0]:.3f} +- {sd[0]:.3f} dB; "
              f"on axis {m[1]:.3f}; corner {m[2]:.3f}; edge middle {m[3]:.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch", type=int, nargs="+", default=[20], help="patch sides in mm")
    ap.add_argument("--draws", type=int, default=6, help="aperture layouts for the taper question")
    a = ap.parse_args(argv)
    cfg = resolve_config(ROOT / "configs" / "experiments" / "E14_null_cost_2d.yaml")
    cfg["operator"]["quadrature_um"] = 200
    lam, z, na = acoustics(cfg)
    kc = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm")
    for roi in a.patch:
        cfg["scene"]["roi_mm"] = roi
        print(f"patch {roi} x {roi} mm, layout seed {cfg['array'].get('layout_seed', 0)}:")
        directions(cfg, lam, z, na, kc)
        tapered(cfg, lam, z, na, kc, a.draws)
    return 0


if __name__ == "__main__":
    sys.exit(main())
