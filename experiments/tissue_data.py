"""What the tissue experiments (E15-E19) share: one array, one screen, one speckle medium.

    cfg -> TissueWorld: the gained point operator, its displacement kernel, the medium
    (asterism.tissue.scene.Tissue), and the numbers the nulls and the scenes need

Draw order from one generator: screen, scatterers. Everything else (clutter, patches, noise) is
drawn by the experiment after these two, so two experiments with the same seed see the same
array, screen and medium.

Settings live in the ``tissue:`` block of an experiment config (never in base.yaml):

    scatterers_per_node   scatterers per quadrature node of the operator over the ROI
    complex_reflectivity  complex circular reflectivity (a volume seen through one cell) or real
    w_um                  the two-way width extents are measured in (E1: 1084 um at the patch)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from asterism.estimator.whiten import Whitener, from_clutter_basis
from asterism.forward.clutter import band_modes, mode_count_1d
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.operator import Operator
from asterism.forward.skull import sample_screen
from asterism.geometry.na import k_max
from asterism.synth.scatter import diffuse, sheet
from asterism.tissue.fields import modes_at
from asterism.tissue.nulls import carrier_fields
from asterism.tissue.scene import Tissue
from asterism.units import Q_, Quantity

from .forward_data import acoustics, build_aperture, operator_for

LOCAL_STEP_UM = 25.0          # finite-difference step of the local modes (derivatives of the kernel in x)


@dataclass(frozen=True, eq=False)
class TissueWorld:
    op: Operator                     # the gained point operator (detection, and the harness's template)
    opD: DisplacementOperator        # its displacement kernel (the template of something that moves)
    tissue: Tissue                   # the medium through the same array and gains
    lam: Quantity
    k_c: Quantity
    n_signal: float                  # modes of the signal band over the ROI (the null-cost bookkeeping)
    w_um: float

    @property
    def grid_um(self) -> np.ndarray:
        return self.op.grid

    def clutter_patterns(self) -> np.ndarray:
        """(MQ, 2J+1): the change each band-limited displacement mode makes on THIS medium, per nm."""
        modes = modes_at(self.tissue.x_um, self.op.grid, self.k_c)
        return self.tissue.changes(modes).reshape(modes.shape[0], -1).T


def tissue_world(cfg: dict, rng: np.random.Generator, *, medium: str = "diffuse") -> TissueWorld:
    """Array, screen and medium for one seed. ``medium``: ``diffuse`` (speckle) or ``sheet`` (one
    scatterer of unit reflectivity density per node: the harness's uniformly reflecting sheet)."""
    ts = cfg["tissue"]
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    op0 = operator_for(cfg, ap, lam, z)
    M, Q = op0.shape
    screen = sample_screen(1, M, Q, float(cfg["skull"]["gain_lognormal_sigma"]), rng)
    op = op0.with_gains(screen.gain_tx[0], screen.gain_rx[0])
    if medium == "diffuse":
        scatterers = diffuse(op.roi, z, int(ts["scatterers_per_node"]) * op.n_nodes, rng,
                             complex_chi=bool(ts.get("complex_reflectivity", True)))
    elif medium == "sheet":
        scatterers = sheet(Q_(op.grid, "um"), z)
    else:
        raise ValueError(f"medium {medium!r} is not diffuse or sheet")
    k_c = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm")
    return TissueWorld(op=op, opD=DisplacementOperator(op), tissue=Tissue(ap, lam, scatterers, op.gain_tx, op.gain_rx),
                       lam=lam, k_c=k_c, n_signal=mode_count_1d(k_max(lam, na), Q_(op.n_nodes * op.dx, "um")),
                       w_um=float(ts["w_um"]))


def known_null(world: TissueWorld) -> Whitener:
    """The clutter null with the scatterers known: the span of every band-limited displacement
    mode's change on this medium. The ceiling for any null a receiver could build or learn."""
    assert band_modes(Q_(world.op.grid, "um"), world.k_c).shape[0] == world.clutter_patterns().shape[1]
    return from_clutter_basis(world.clutter_patterns(), world.op.shape, world.n_signal)


def carrier(world: TissueWorld, rcond: float = 1e-10) -> np.ndarray:
    """(N,) reflectivity per um on the operator's grid, estimated by least squares from the
    resting matrix (noise-free here: the resting echo is 74 dB above a 12 nm change and is
    averaged over every block)."""
    eig = np.linalg.eigh(world.op.gram)
    return carrier_fields(world.tissue.rest(), world.op, eig, [rcond])[f"ls_{float(rcond):.0e}"][0]


def local_columns(opD, x_um: float, order: int, step_um: float = LOCAL_STEP_UM) -> list:
    """[D, dD/dx, d2D/dx2, d3D/dx3][: order + 1] at ``x_um``, each (M, Q): the displacement
    kernel of a point and its lateral derivatives, by central differences. A displaced patch of
    speckle narrower than a resolution cell is a combination of these with free complex
    coefficients (its reflectivity moments): the point term, then the local modes."""
    if not 0 <= int(order) <= 3:
        raise ValueError("local modes are built to order 3")
    h = float(step_um)
    D = {k: opD.point_response(float(x_um) + k * h) for k in ((-2, -1, 0, 1, 2) if order >= 3 else (-1, 0, 1) if order >= 1 else (0,))}
    cols = [D[0]]
    if order >= 1:
        cols.append((D[1] - D[-1]) / (2 * h))
    if order >= 2:
        cols.append((D[1] - 2 * D[0] + D[-1]) / h**2)
    if order >= 3:
        cols.append((D[2] - 2 * D[1] + 2 * D[-1] - D[-2]) / (2 * h**3))
    return cols


def orthonormal_sequence(columns: list) -> np.ndarray:
    """(n, k) Gram-Schmidt of the given vectors IN ORDER (each off all before it); a column that
    is numerically inside the span of its predecessors is returned as zeros."""
    out = []
    for c in columns:
        v = np.asarray(c).reshape(-1).astype(complex)
        n0 = float(np.linalg.norm(v))
        for q in out:
            v = v - q * np.vdot(q, v)
        n1 = float(np.linalg.norm(v))
        out.append(v / n1 if n0 > 0 and n1 > 1e-10 * n0 else np.zeros_like(v))
    return np.stack(out, axis=1)
