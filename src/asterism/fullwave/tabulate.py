"""The wave solver's responses through a synthetic skull, as a transfer table.

Why. E13 measured how far one per-element screen holds through a skull, and kept no matrix:
nothing downstream could use what the solver knew. Here the three one-way responses of a skull
draw are kept -- ``G_true`` (through the skull), ``G_ref`` (the homogeneous fluid on the same
grid) and ``G_plate`` (the same skull with its randomness switched off) -- and their ratio

    T[m, j] = G_true[m, j] / G_ref[m, j]

on the ROI nodes x_j is returned. T IS a sampled gain field: the harness's operator multiplies
free-space steering by a gain per element that may vary with the source position
(forward/skull.py::GainField), and dividing by the solver's own free-space field removes what
belongs to the solver and not to the skull -- cylindrical spreading, grid dispersion and the
discretisation of the source. The harness's steering restores 1 / r. So
``Operator.with_gains(TransferField.from_table(x_um, T))`` is the operator of the wave-simulated
skull, and no new operator class is needed. :func:`reference_as_steering` checks the premise of
that sentence: the solver's free-space field, converted from two dimensions to three, IS
forward.steering per entry.

The geometry, the medium and the solver settings are E13's (experiments/fullwave_seed.py:
``geometry``, ``medium``, ``materials``; the same seed gives the same skull), read from the same
``fullwave`` config block. That module belongs to the harness layer and is imported when a
function here is called, as validate/remount.py does: the repository root has to be importable.

Cache. A medium costs 4 s to 2 min to solve, and E20, E22 and E23 need the same skulls. With
``cache`` (a directory) every solved response is stored there under a name made from everything
it depends on -- solver settings, array, ROI, the skull's parameters, the seed, the points, the
package version -- and read back instead of being solved again; the bits are the same either
way (tests/test_tabulate.py). ``cache=None`` (default) writes nothing and solves; the two
responses that do not depend on the seed are then kept in memory for the life of the process.
A cache directory must not outlive a change of the solver within one package version.

Limits (docs/design/fullwave_design.md, section 8): two-dimensional, fluid (no shear wave: ROI points
beyond about 14 mm off axis are past the critical angle of the bone), one frequency, a
synthetic voxelised skull, nothing behind the array.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .. import __version__
from ..forward.steering import steering_matrix
from ..geometry.array import Aperture
from ..geometry.na import wavelength
from ..units import Q_
from . import helmholtz as hz
from . import skull as fw_skull
from .screen import operator_error

SOLVER_KEYS = ("dx_um", "refine", "stencil", "pml_mm", "margin_mm", "obliquity", "roi_point_um", "fluid_rho_kg_m3")
RANDOM_KEYS = ("thickness_rms_fraction", "thickness_fwhm_mm", "roughness_rms_um", "roughness_fwhm_mm")
SEEDLESS = ("slab", "none")                 # kinds of skull that have no realisation
_MEMO: dict = {}                            # in-process: the responses that do not depend on the seed
_MEMO_MAX = 8
_ANGLES = np.linspace(0.0, np.pi / 4.0, 181)


@dataclass(frozen=True)
class Responses:
    """One skull draw as the array sees it. Arrays are (M, N) on the focal line, or (Z, M, N)
    when depths were asked for: M elements, N lateral nodes, Z depths."""

    x_um: np.ndarray            # (N,) lateral nodes of the table
    depths_um: np.ndarray       # (Z,) depth of each plane (the focal depth alone by default)
    element_x_um: np.ndarray    # (M,) the harness's element positions, on z = 0
    G_true: np.ndarray          # through the skull
    G_ref: np.ndarray           # the homogeneous fluid, same grid
    G_plate: np.ndarray         # the skull without its randomness (the slab: itself; no skull: the fluid)
    n_unknowns: int             # of the solve through the skull

    @property
    def T(self) -> np.ndarray:
        """The skull as a gain field on the nodes, relative to the solver's free-space field."""
        return self.G_true / self.G_ref

    @property
    def T_plate(self) -> np.ndarray:
        """The same for the nominal plate: what a model that knows the flat skull starts from."""
        return self.G_plate / self.G_ref


def _body():
    from experiments import fullwave_seed          # the harness layer: needs the repo root on sys.path

    return fullwave_seed


def _solve(cfg: dict, geom, med, receivers_um: np.ndarray) -> tuple:
    """((M, R) responses of every element to the (R, 2) receivers [x, z] through ``med``, unknowns):
    experiments.fullwave_seed.one_way with the receivers free (it is tested bitwise against it)."""
    fw = cfg["fullwave"]
    factor = int(fw.get("refine", 1) or 1)
    fine = fw_skull.refine(med, factor)
    h = geom.h_um / factor
    origin = fw_skull.refined_origin(Q_([geom.x_um[0], geom.z_um[0]], "um"), Q_(geom.h_um, "um"), factor)
    fact = hz.factorise(fine.c, fine.rho, fine.alpha, Q_(h, "um"), geom.frequency,
                        pml_cells=int(round(1000.0 * float(fw["pml_mm"]) / h)), stencil=str(fw["stencil"]), origin=origin)
    return hz.greens(fact, geom.elements, Q_(receivers_um, "um"), obliquity=bool(fw["obliquity"])), fact.n_unknowns


def _flat(cfg: dict) -> dict:
    """The config of the nominal plate: this skull with its randomness switched off."""
    flat = copy.deepcopy(cfg)
    flat["fullwave"]["skull"].update({"thickness_rms_fraction": 0.0, "roughness_rms_um": 0.0})
    return flat


def _key(cfg: dict, what: str, seed, receivers_um: np.ndarray) -> str:
    """Everything a response depends on, as text: its cache name is the digest of this."""
    fw, ac, ar = cfg["fullwave"], cfg["acoustics"], cfg["array"]
    sk = dict(fw["skull"])
    kind = str(sk["kind"])
    payload = {"asterism": __version__, "what": what,
               "solver": {k: fw.get(k) for k in SOLVER_KEYS},
               "acoustics": {k: ac[k] for k in ("frequency_mhz", "sound_speed_m_s", "na", "focal_depth_mm")},
               "array": {"kind": ar.get("kind", "random_sparse"), "n_elements": ar["n_elements"],
                         "layout_seed": ar.get("layout_seed", 0)},
               "roi_mm": cfg["scene"]["roi_mm"],
               "receivers": hashlib.sha256(np.ascontiguousarray(receivers_um, dtype=float).tobytes()).hexdigest()}
    if what == "true":
        payload["skull"] = sk
        payload["seed"] = None if kind in SEEDLESS else int(seed)
    elif what == "plate":
        payload["skull"] = {k: v for k, v in sk.items() if k not in RANDOM_KEYS}
        payload["skull"]["kind"] = kind if kind in SEEDLESS else "layers"       # rough and smooth share their plate
    return json.dumps(payload, sort_keys=True, default=str)


def _response(cfg: dict, geom, what: str, seed, receivers_um: np.ndarray, cache, build) -> tuple:
    """(G, unknowns) of one medium: from memory, from ``cache``, or solved (and then stored)."""
    key = _key(cfg, what, seed, receivers_um)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    path = None if cache is None else Path(cache) / f"{what}-{digest}.npz"
    out = _MEMO.get(digest) if what != "true" else None
    if out is None and path is not None and path.exists():
        with np.load(path, allow_pickle=False) as f:
            if str(f["key"]) != key:
                raise ValueError(f"{path} holds another response than its name says")
            out = (np.array(f["G"]), int(f["n_unknowns"]))
    if out is None:
        out = _solve(cfg, geom, build(), receivers_um)
    if path is not None and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, G=out[0], n_unknowns=out[1], key=key)
        os.replace(tmp, path)                              # whole or absent: workers share the directory
    if what != "true":
        if len(_MEMO) >= _MEMO_MAX:
            _MEMO.clear()
        _MEMO[digest] = out
    return out


def responses(cfg: dict, seed: int, depths_um=None, *, x_um=None, cache=None) -> Responses:
    """The three one-way responses of the skull ``cfg["fullwave"]["skull"]`` drawn from ``seed``.

    ``depths_um`` (um below the array; default: the focal depth alone) and ``x_um`` (default:
    the ROI nodes of ``experiments.fullwave_seed.geometry``) place the points; they need not be
    nodes of the solver, which reads off-node points with cubic Lagrange weights. With depths
    the arrays gain a leading axis. ``cache``: a directory (module docstring)."""
    fs = _body()
    geom = fs.geometry(cfg)
    x = np.asarray(geom.roi_x_um if x_um is None else x_um, dtype=float).reshape(-1)
    z = np.asarray([geom.depth_um] if depths_um is None else depths_um, dtype=float).reshape(-1)
    if z.size == 0 or x.size == 0:
        raise ValueError("tabulate: no points")
    if z.min() < geom.z_um[0] or z.max() > geom.z_um[-1] or x.min() < geom.x_um[0] or x.max() > geom.x_um[-1]:
        raise ValueError("tabulate: a point lies outside the grid of the solver")
    receivers = np.column_stack([np.tile(x, z.size), np.repeat(z, x.size)])
    kind = str(cfg["fullwave"]["skull"]["kind"])
    fluid, _, _, exponent = fs.materials(cfg)

    def homogeneous():
        return fw_skull.homogeneous(Q_(geom.x_um, "um"), Q_(geom.z_um, "um"), geom.frequency, fluid=fluid, exponent=exponent)

    G_ref, _ = _response(cfg, geom, "ref", None, receivers, cache, homogeneous)
    if kind == "none":
        G_true, n_unknowns = _response(cfg, geom, "ref", None, receivers, cache, homogeneous)
    else:
        G_true, n_unknowns = _response(cfg, geom, "true", seed, receivers, cache, lambda: fs.medium(cfg, geom, seed))
    if kind in SEEDLESS:
        G_plate = G_true
    else:
        flat = _flat(cfg)
        G_plate, _ = _response(cfg, geom, "plate", None, receivers, cache, lambda: fs.medium(flat, geom, 0))

    def shaped(G: np.ndarray) -> np.ndarray:
        if depths_um is None:
            return G
        return np.ascontiguousarray(G.reshape(G.shape[0], z.size, x.size).transpose(1, 0, 2))

    return Responses(x_um=x, depths_um=z, element_x_um=np.asarray(geom.element_x_um, dtype=float),
                     G_true=shaped(G_true), G_ref=shaped(G_ref), G_plate=shaped(G_plate), n_unknowns=int(n_unknowns))


def tabulate(cfg: dict, seed: int, depths_um=None, *, cache=None) -> np.ndarray:
    """T = G_true / G_ref on the ROI nodes for the skull drawn from ``seed``: (M, N) complex, or
    (Z, M, N) with ``depths_um``. :func:`responses` gives the nodes and the three responses."""
    return responses(cfg, seed, depths_um, cache=cache).T


def _lam(cfg: dict):
    ac = cfg["acoustics"]
    return wavelength(Q_(float(ac["frequency_mhz"]), "MHz"), Q_(float(ac["sound_speed_m_s"]), "m/s"))


def steering(cfg: dict, element_x_um: np.ndarray, x_um: np.ndarray, depth_um: float) -> np.ndarray:
    """(M, N) forward.steering of elements on z = 0 looking along +z to points at one depth."""
    pos = np.zeros((np.size(element_x_um), 3))
    pos[:, 0] = element_x_um
    ap = Aperture(positions=Q_(pos, "um"), normals=np.tile(np.array([0.0, 0.0, 1.0]), (pos.shape[0], 1)), kind="table")
    pts = np.zeros((np.size(x_um), 3))
    pts[:, 0], pts[:, 2] = x_um, float(depth_um)
    return steering_matrix(ap, Q_(pts, "um"), _lam(cfg))


def reference_as_steering(cfg: dict, r: Responses, *, dispersion: bool = True) -> np.ndarray:
    """The solver's free-space field in the harness's units: G_ref sqrt(8 pi k / r) e^{i pi / 4}.

    The solver's element is the z-dipole whose field is -(1/4) H1^(2)(k r) cos(theta), which far
    from the source is sqrt(1 / (8 pi k r)) e^{-i (k r + pi / 4)} cos(theta); the factor turns
    that into steering's exp(-i k r) cos(theta) / r. ``dispersion`` takes k as the stencil's own
    wavenumber along each ray (it differs from omega / c by up to 9.5e-4, 0.3 rad over 40 mm at
    2 MHz) and refers the phase back to the nominal k, so that the result is comparable with
    ``forward.steering.steering_matrix`` entry by entry. For a table on the focal line."""
    if r.G_ref.ndim != 2:
        raise ValueError("reference_as_steering: one plane at a time")
    k = 2.0 * np.pi / float(_lam(cfg).to("um").magnitude)
    dx = r.x_um[None, :] - r.element_x_um[:, None]
    depth = float(r.depths_um[0])
    dist = np.sqrt(dx**2 + depth**2)
    k_ray = np.full(dist.shape, k)
    if dispersion:
        fw = cfg["fullwave"]
        h = float(fw["dx_um"]) / int(fw.get("refine", 1) or 1)
        table = np.array([hz.numerical_wavenumber(k * h, a, str(fw["stencil"])) for a in _ANGLES]) / h
        angle = np.arctan2(np.abs(dx), depth)
        k_ray = np.interp(np.minimum(angle, np.pi / 2.0 - angle), _ANGLES, table)
    return r.G_ref * np.sqrt(8.0 * np.pi * k_ray / dist) * np.exp(1j * (np.pi / 4.0 + (k_ray - k) * dist))


def midnode_error(cfg: dict, seed: int, *, cache=None) -> float:
    """How well the table's cubic spline stands in for the solver between the nodes: the largest
    two-way error, over the points half-way between two ROI nodes, of a point source built from
    the splined table against one built from the solver's own value there."""
    nodes = responses(cfg, seed, cache=cache)
    mid = 0.5 * (nodes.x_um[:-1] + nodes.x_um[1:])
    direct = responses(cfg, seed, x_um=mid, cache=cache)
    A = steering(cfg, nodes.element_x_um, mid, float(nodes.depths_um[0]))
    return float(np.max(operator_error(direct.T * A, CubicSpline(nodes.x_um, nodes.T, axis=1)(mid) * A)))
