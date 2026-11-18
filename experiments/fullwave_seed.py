"""E13: over what patch size does a skull act on the Tx-Rx operator as one per-element screen?

The harness's forward model multiplies free-space steering by one complex gain per element
(forward/skull.py). In a real skull the aberration depends on the path, so on where the
source is. One seed here = one synthetic layered skull (asterism.fullwave.skull) at the
operating point's geometry: the array elements of the harness on z = 0, the region of
interest on the line at the focal depth, the skull in between. The wave solver
(asterism.fullwave.helmholtz) gives the true one-way responses G_true[m, x] of every element
to every ROI point and, on the same grid, a reference G_ref[m, x]; for each patch size the
best per-element screen is fitted (asterism.fullwave.screen) and the relative error eps_K of
a point source's two-way matrix is recorded. Two references, two patch layouts, five readings:

    reference   free-space (the homogeneous fluid: the harness's model, the premise as coded)
                plate      (the same skull without its randomness: flat layers of the nominal
                            thickness; what a steering model that knows the plate would leave)
    layout      centred    one patch of that size on the axis -- the operating point as the
                           appendix draws it; all its paths are below the critical angle of
                           the bone up to a patch of about 27 mm
                tiled      the whole ROI tiled with patches of that size, each with its own
                           screen, the error averaged over all ROI points (and over three
                           bands of |x|)
    reading     eps_K itself; its amplitude part; its phase part; the error left when every
                point may take a free complex amplitude (scaled); and the error left when its
                position may be fitted as well (registered)

The patch size at which the seed-mean error crosses 1.9e-3 (what the appendix's p = 1
precision needs) and 2e-2 (what the pilot calibration delivers at 600 s) is the result;
nothing here judges a ledger claim.

The fluid model has no shear wave: beyond the critical angle of cortical bone (33 degrees at
2800 m/s) it transmits almost nothing where a real skull converts to shear. Paths from the
array to ROI points beyond about 14 mm off axis cross that angle, so the outer bands of the
tiled figures describe the fluid model more than a skull.

``run_seed`` / ``summarise`` are the per-seed body for experiments.sweep; ``e13_fullwave_screen``
is the experiment. Checks run after the sweep on one case and seed (``fullwave.checks``): the
same voxelised skull on a grid twice as fine and a PML twice as thick, each against a fixed
tolerance on the relative change of both free-space curves at every patch size; and, for
information only, skulls drawn on a lattice twice as fine (the voxel pitch is part of the
skull model, so those measure the model, not the solver).
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

from asterism.forward.skull import two_way_loss_db
from asterism.fullwave import helmholtz as hz
from asterism.fullwave import skull as fw_skull
from asterism.fullwave.screen import fit_screen
from asterism.geometry.isoplanatic import patch_index, tile
from asterism.units import Q_, Quantity, db_from_amplitude_ratio

from .forward_data import acoustics, build_aperture
from .sweep import set_path

BARS = (1.9e-3, 2.0e-2)             # appendix C.3.3 requirement; pilot calibration at 600 s (docs/FINDINGS.md, E2)
PARTS = ("", "_amplitude", "_phase", "_scaled", "_registered")
ATTRS = ("eps_point", "eps_amplitude", "eps_phase", "eps_scaled", "eps_registered")
BANDS = ("inner", "middle", "outer")                # thirds of the half-ROI in |x|
_BASE = tuple(f"eps_{w}{p}" for w in ("centred", "tiled") for p in PARTS) + tuple(f"eps_tiled_{b}" for b in BANDS)
CURVES = _BASE + tuple(n.replace("eps_", "eps_plate_", 1) for n in _BASE)      # free-space reference, then plate
CROSSED = ("eps_centred", "eps_tiled", "eps_centred_registered", "eps_tiled_registered",
           "eps_plate_centred", "eps_plate_tiled", "eps_plate_centred_registered", "eps_plate_tiled_registered")
SCALARS = ("insertion_loss_db", "aberration_ns_rms", "aberration_fwhm_mm")
_REFERENCE_CACHE: dict = {}


@dataclass(frozen=True)
class Geometry:
    """The model lattice (voxel centres) and the points on it, all in um."""

    x_um: np.ndarray            # lateral nodes
    z_um: np.ndarray            # depth nodes; the array is on z = 0
    h_um: float
    element_x_um: np.ndarray    # (M,) the harness's element positions
    roi_x_um: np.ndarray        # (N,) ROI points at the focal depth
    depth_um: float
    frequency: Quantity

    @property
    def elements(self) -> Quantity:
        return Q_(np.column_stack([self.element_x_um, np.zeros(self.element_x_um.size)]), "um")

    @property
    def roi(self) -> Quantity:
        return Q_(np.column_stack([self.roi_x_um, np.full(self.roi_x_um.size, self.depth_um)]), "um")


def geometry(cfg: dict) -> Geometry:
    """The operating point on the solver's lattice: the harness's aperture (same layout seed)
    on z = 0, ROI points every ``fullwave.roi_point_um`` across ``scene.roi_mm`` at the focal
    depth, and margins around both. ROI points and the rows z = 0 and z = focal depth are nodes."""
    lam, z_f, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z_f, na)
    fw = cfg["fullwave"]
    h = float(fw["dx_um"])
    half = 1000.0 * float(cfg["scene"]["roi_mm"]) / 2.0
    step = float(fw.get("roi_point_um", h))
    n_roi = int(round(2.0 * half / step))
    roi_x = -half + (np.arange(n_roi) + 0.5) * step
    mg = fw["margin_mm"]
    reach = half + 1000.0 * float(mg["lateral"])
    x0 = roi_x[0] - int(np.floor((roi_x[0] + reach) / h + 1e-9)) * h
    x = x0 + h * np.arange(int(np.floor((reach - x0) / h + 1e-9)) + 1)
    z_top = -1000.0 * float(mg["behind_array"])
    depth = float(z_f.to("um").magnitude)
    z = z_top + h * np.arange(int(round((depth + 1000.0 * float(mg["beyond_focus"]) - z_top) / h)) + 1)
    on_node = lambda v, grid: np.all(np.abs((v - grid[0]) / h - np.round((v - grid[0]) / h)) < 1e-6)   # noqa: E731
    if not (on_node(roi_x, x) and on_node(np.array([0.0, depth]), z)):
        raise ValueError("fullwave: ROI points, z = 0 and the focal depth must fall on nodes; "
                         "make roi_point_um, the margins and the focal depth multiples of dx_um")
    el_x = np.asarray(ap.positions.to("um").magnitude[:, 0], dtype=float)
    if el_x.min() < x[2] or el_x.max() > x[-3]:
        raise ValueError("fullwave: the aperture does not fit inside the lateral margin")
    return Geometry(x_um=x, z_um=z, h_um=h, element_x_um=el_x, roi_x_um=roi_x, depth_um=depth,
                    frequency=Q_(float(cfg["acoustics"]["frequency_mhz"]), "MHz"))


def materials(cfg: dict) -> tuple:
    """(fluid, cortical, trabecular, absorption exponent) from the config."""
    sk = cfg["fullwave"]["skull"]

    def mat(d: dict) -> fw_skull.Material:
        return fw_skull.Material(Q_(float(d["c_m_s"]), "m/s"), Q_(float(d["rho_kg_m3"]), "kg/m**3"),
                                 float(d.get("alpha_db_cm_500khz", 0.0)))

    fluid = fw_skull.Material(Q_(float(cfg["acoustics"]["sound_speed_m_s"]), "m/s"),
                              Q_(float(cfg["fullwave"]["fluid_rho_kg_m3"]), "kg/m**3"), 0.0)
    return fluid, mat(sk["cortical"]), mat(sk["trabecular"]), float(sk["absorption_exponent"])


def medium(cfg: dict, geom: Geometry, seed: int) -> fw_skull.Medium:
    """The seed's medium on the model lattice: ``layered`` (thickness variation and interface
    roughness), ``smooth`` (the same skull drawn without the roughness: what the roughness
    assumption contributes is the difference), ``slab`` (the flat homogeneous control) or ``none``."""
    sk = cfg["fullwave"]["skull"]
    fluid, cortical, trabecular, exponent = materials(cfg)
    x, z = Q_(geom.x_um, "um"), Q_(geom.z_um, "um")
    kind = str(sk["kind"])
    if kind == "none":
        return fw_skull.homogeneous(x, z, geom.frequency, fluid=fluid, exponent=exponent)
    thickness, standoff = Q_(float(sk["thickness_mm"]), "mm"), Q_(float(sk["standoff_mm"]), "mm")
    if kind == "slab":
        return fw_skull.flat_slab(x, z, thickness, standoff, geom.frequency, fluid=fluid, bone=cortical, exponent=exponent)
    if kind in ("layered", "smooth"):
        roughness = 0.0 if kind == "smooth" else float(sk["roughness_rms_um"])
        return fw_skull.layered_skull(
            x, z, thickness, standoff, geom.frequency, np.random.default_rng(int(seed)), fluid=fluid,
            cortical=cortical, trabecular=trabecular, exponent=exponent, fractions=tuple(sk["layer_fractions"]),
            thickness_rms_fraction=float(sk["thickness_rms_fraction"]), thickness_fwhm=Q_(float(sk["thickness_fwhm_mm"]), "mm"),
            roughness_rms=Q_(roughness, "um"), roughness_fwhm=Q_(float(sk["roughness_fwhm_mm"]), "mm"))
    raise ValueError(f"fullwave.skull.kind must be layered, smooth, slab or none; got {kind!r}")


def one_way(cfg: dict, geom: Geometry, med: fw_skull.Medium) -> tuple:
    """((M, N) responses of every element to every ROI point through ``med``, unknowns).
    ``fullwave.refine`` > 1 solves the same voxels on a finer grid (skull.refine)."""
    fw = cfg["fullwave"]
    factor = int(fw.get("refine", 1) or 1)
    fine = fw_skull.refine(med, factor)
    h = geom.h_um / factor
    origin = fw_skull.refined_origin(Q_([geom.x_um[0], geom.z_um[0]], "um"), Q_(geom.h_um, "um"), factor)
    fact = hz.factorise(fine.c, fine.rho, fine.alpha, Q_(h, "um"), geom.frequency,
                        pml_cells=int(round(1000.0 * float(fw["pml_mm"]) / h)), stencil=str(fw["stencil"]), origin=origin)
    return hz.greens(fact, geom.elements, geom.roi, obliquity=bool(fw["obliquity"])), fact.n_unknowns


def _grid_key(cfg: dict) -> tuple:
    fw, ac, ar = cfg["fullwave"], cfg["acoustics"], cfg["array"]
    return (float(fw["dx_um"]), int(fw.get("refine", 1) or 1), float(fw["pml_mm"]), str(fw["stencil"]), bool(fw["obliquity"]),
            float(fw.get("roi_point_um", fw["dx_um"])), tuple(sorted(fw["margin_mm"].items())), float(fw["fluid_rho_kg_m3"]),
            float(ac["frequency_mhz"]), float(ac["sound_speed_m_s"]), float(ac["na"]), float(ac["focal_depth_mm"]),
            float(cfg["scene"]["roi_mm"]), str(ar.get("kind", "random_sparse")), int(ar["n_elements"]), int(ar.get("layout_seed", 0)))


def reference(cfg: dict, geom: Geometry) -> np.ndarray:
    """The free-space reference: the homogeneous fluid on the same grid, once per process and grid."""
    key = ("free",) + _grid_key(cfg)
    if key not in _REFERENCE_CACHE:
        fluid, _, _, exponent = materials(cfg)
        ref = fw_skull.homogeneous(Q_(geom.x_um, "um"), Q_(geom.z_um, "um"), geom.frequency, fluid=fluid, exponent=exponent)
        _REFERENCE_CACHE[key] = one_way(cfg, geom, ref)[0]
    return _REFERENCE_CACHE[key]


def plate_reference(cfg: dict, geom: Geometry) -> np.ndarray:
    """The plate reference: this config's skull with its randomness switched off (flat layers
    of the nominal thickness), once per process; the empty medium is its own."""
    sk = cfg["fullwave"]["skull"]
    if str(sk["kind"]) == "none":
        return reference(cfg, geom)
    key = ("plate", json.dumps(sk, sort_keys=True, default=str)) + _grid_key(cfg)
    if key not in _REFERENCE_CACHE:
        flat = copy.deepcopy(cfg)
        flat["fullwave"]["skull"].update({"thickness_rms_fraction": 0.0, "roughness_rms_um": 0.0})
        _REFERENCE_CACHE[key] = one_way(flat, geom, medium(flat, geom, 0))[0]
    return _REFERENCE_CACHE[key]


def patch_curves(G_true: np.ndarray, G_ref: np.ndarray, roi_x_um: np.ndarray, patch_mm: list, roi_mm: float) -> tuple:
    """(curves, per-point errors) of the screen fit against patch size, for one reference.

    ``curves``: {name: [value per patch size]} for the free-space names of CURVES, plus the
    realised ``patch_mm`` (the ROI over a whole number of patches) and ``points_per_patch``;
    per-point errors: (n_sizes, N) eps_K of the tiled fit. The centred patch is the same
    number of consecutive points about the axis.
    """
    half = roi_mm / 2.0
    n = roi_x_um.size
    absx = np.abs(roi_x_um) / 1000.0
    bands = {"inner": absx < half / 3.0, "middle": (absx >= half / 3.0) & (absx < 2.0 * half / 3.0), "outer": absx >= 2.0 * half / 3.0}
    dG_ref = np.gradient(G_ref, roi_x_um, axis=1)                             # lateral tangent of the reference
    out: dict = {k: [] for k in _BASE}
    out["patch_mm"], out["points_per_patch"] = [], []
    per_point = []
    for size in patch_mm:
        n_patches = max(1, int(round(roi_mm / float(size))))
        tiling = tile(Q_([-half, half], "mm"), n_patches)
        fit = fit_screen(G_true, G_ref, np.asarray(patch_index(Q_(roi_x_um, "um"), tiling)), dG_ref)
        m = max(1, min(n, int(round(n / n_patches))))
        i0 = (n - m) // 2
        mid = fit_screen(G_true[:, i0:i0 + m], G_ref[:, i0:i0 + m], np.zeros(m, dtype=int), dG_ref[:, i0:i0 + m])
        out["patch_mm"].append(float(roi_mm / n_patches))
        out["points_per_patch"].append(int(m))
        for part, attr in zip(PARTS, ATTRS):
            out["eps_tiled" + part].append(float(getattr(fit, attr).mean()))
            out["eps_centred" + part].append(float(getattr(mid, attr).mean()))
        for band, mask in bands.items():
            out[f"eps_tiled_{band}"].append(float(fit.eps_point[mask].mean()) if mask.any() else float("nan"))
        per_point.append(fit.eps_point)
    return out, np.stack(per_point)


def crossing(patch_mm, eps, bar: float) -> tuple:
    """(patch size in mm, status) where the curve first reaches ``bar``, sizes ascending.

    ``crossed``: interpolated in log-log between the two sizes that bracket it;
    ``below_range``: already above the bar at the smallest size (the value is that size, an
    upper bound); ``never``: below the bar at every size (the value is nan)."""
    size, e = np.asarray(patch_mm, dtype=float), np.asarray(eps, dtype=float)
    order = np.argsort(size)
    size, e = size[order], e[order]
    above = np.nonzero(e >= bar)[0]
    if above.size == 0:
        return float("nan"), "never"
    i = int(above[0])
    if i == 0:
        return float(size[0]), "below_range"
    if e[i - 1] <= 0.0:
        return float(size[i]), "crossed"
    t = (np.log(bar) - np.log(e[i - 1])) / (np.log(e[i]) - np.log(e[i - 1]))
    return float(np.exp(np.log(size[i - 1]) + t * (np.log(size[i]) - np.log(size[i - 1])))), "crossed"


def aberration(gains: np.ndarray, element_x_um: np.ndarray, frequency_hz: float) -> tuple:
    """(rms in ns, autocorrelation FWHM in mm) of the arrival-time profile of one screen.

    The arrival time of element m is -arg(g_m) / omega (a delay makes the phase more
    negative in the harness convention), unwrapped along the aperture. A quadratic in x_m is
    removed first: a flat plate already delays and refocuses, and the aberration literature
    quotes what is left. The FWHM is twice the lag at which the autocorrelation of the
    residual, resampled every 100 um, first falls to one half (nan if it never does).
    """
    order = np.argsort(element_x_um)
    x = element_x_um[order]
    tau = -np.unwrap(np.angle(gains[order])) / (2.0 * np.pi * frequency_hz) * 1e9          # ns
    resid = tau - np.polyval(np.polyfit(x, tau, 2), x)
    rms = float(np.sqrt(np.mean(resid**2)))
    grid = np.arange(x[0], x[-1], 100.0)
    r = np.interp(grid, x, resid)
    r = r - r.mean()
    var = float(np.mean(r**2))
    if var == 0.0 or grid.size < 8:
        return rms, float("nan")
    lags = np.arange(1, grid.size // 2)
    acf = np.array([np.mean(r[:-k] * r[k:]) for k in lags]) / var
    below = np.nonzero(acf <= 0.5)[0]
    if below.size == 0:
        return rms, float("nan")
    k = int(below[0])
    prev = 1.0 if k == 0 else float(acf[k - 1])
    lag = (lags[k] - 1) + (prev - 0.5) / (prev - float(acf[k]))
    return rms, float(2.0 * lag * 100.0 / 1000.0)


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw arrays) for one skull: the error curves against both references, where
    they cross the bars, and what the skull does to a wave (insertion loss, aberration)."""
    t0 = time.perf_counter()
    fw, sk = cfg["fullwave"], cfg["fullwave"]["skull"]
    geom = geometry(cfg)
    med = medium(cfg, geom, seed)
    G_ref = reference(cfg, geom)
    G_true, n_unknowns = one_way(cfg, geom, med)
    G_plate = G_true if str(sk["kind"]) == "slab" else plate_reference(cfg, geom)      # the slab is its own plate
    roi_mm = float(cfg["scene"]["roi_mm"])
    curves, per_point = patch_curves(G_true, G_ref, geom.roi_x_um, list(fw["patch_mm"]), roi_mm)
    plate, per_point_plate = patch_curves(G_true, G_plate, geom.roi_x_um, list(fw["patch_mm"]), roi_mm)
    curves.update({k.replace("eps_", "eps_plate_", 1): v for k, v in plate.items() if k.startswith("eps_")})

    centre = slice((geom.roi_x_um.size - 1) // 2, geom.roi_x_um.size // 2 + 1)        # the point(s) nearest the axis
    loss = -float(db_from_amplitude_ratio(np.linalg.norm(G_true[:, centre]) / np.linalg.norm(G_ref[:, centre])))
    m = max(1, int(round(1000.0 / (geom.roi_x_um[1] - geom.roi_x_um[0]))))            # the screen of a 1 mm patch on the axis
    i0 = (geom.roi_x_um.size - m) // 2
    screen = fit_screen(G_true[:, i0:i0 + m], G_ref[:, i0:i0 + m], np.zeros(m, dtype=int)).gains[0]
    f_hz = float(geom.frequency.to("Hz").magnitude)
    rms_ns, fwhm_mm = aberration(screen, geom.element_x_um, f_hz)

    rec = {"seed": int(seed), "kind": str(sk["kind"]), "thickness_mm": float(sk["thickness_mm"]),
           "dx_um": float(fw["dx_um"]), "refine": int(fw.get("refine", 1) or 1), "pml_mm": float(fw["pml_mm"]),
           "n_elements": int(G_true.shape[0]), "n_roi_points": int(G_true.shape[1]), "n_unknowns": int(n_unknowns),
           **curves, "bars": list(BARS),
           "insertion_loss_db": loss,
           "appendix_one_way_loss_db": float(two_way_loss_db(float(sk["thickness_mm"]), f_hz / 1e6) / 2.0),
           "aberration_ns_rms": rms_ns, "aberration_fwhm_mm": fwhm_mm, "crossing": {}}
    for name in CROSSED:
        found = [crossing(curves["patch_mm"], curves[name], bar) for bar in BARS]
        rec["crossing"][name] = {"mm": [v for v, _ in found], "status": [s for _, s in found]}
    rec["seconds"] = float(time.perf_counter() - t0)                                   # wall time: not reproducible
    raw = {"eps_point": per_point, "eps_point_plate": per_point_plate, "roi_x_um": geom.roi_x_um,
           "element_x_um": geom.element_x_um, "screen_1mm": screen}
    if med.interfaces is not None:
        raw["interfaces_um"] = np.asarray(med.interfaces.to("um").magnitude)
    if cfg.get("run", {}).get("save_raw_matrices", False):
        raw["G_true"], raw["G_ref"], raw["G_plate"] = G_true, G_ref, G_plate
    return rec, raw


def _interval(values) -> dict:
    """Mean over seeds with a 95 % Student-t interval (nan for one seed)."""
    v = np.asarray(values, dtype=float)
    mean = float(v.mean()) if v.size else float("nan")
    if v.size < 2:
        return {"mean": mean, "ci95": [float("nan"), float("nan")], "min": mean, "max": mean}
    half = float(stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    return {"mean": mean, "ci95": [mean - half, mean + half], "min": float(v.min()), "max": float(v.max())}


def summarise(records: list) -> dict:
    """One cell (a skull kind and thickness): every curve as mean and interval over seeds, and
    the patch size at which the seed-mean curve crosses each bar, with the per-seed spread."""
    if not records:
        return {"n_seeds": 0}
    r0 = records[0]
    out = {"kind": r0["kind"], "thickness_mm": r0["thickness_mm"], "n_seeds": len(records), "refine": r0["refine"],
           "patch_mm": r0["patch_mm"], "points_per_patch": r0["points_per_patch"], "bars": r0["bars"],
           "n_unknowns": r0["n_unknowns"], "seconds_per_seed": float(np.mean([r["seconds"] for r in records])),
           "appendix_one_way_loss_db": r0["appendix_one_way_loss_db"]}
    for name in CURVES:
        per_size = [_interval([r[name][i] for r in records]) for i in range(len(r0["patch_mm"]))]
        out[name] = {k: [p[k] for p in per_size] for k in ("mean", "ci95", "min", "max")}
    for name in SCALARS:
        vals = [r[name] for r in records if np.isfinite(r[name])]
        out[name] = _interval(vals) if vals else {"mean": float("nan"), "ci95": [float("nan")] * 2, "min": float("nan"), "max": float("nan")}
    out["crossing"] = {}
    for name in CROSSED:
        rows = []
        for j, bar in enumerate(r0["bars"]):
            value, status = crossing(r0["patch_mm"], out[name]["mean"], bar)
            seeds = [(r["crossing"][name]["mm"][j], r["crossing"][name]["status"][j]) for r in records]
            crossed = [v for v, s in seeds if s == "crossed"]
            rows.append({"bar": bar, "patch_mm": value, "status": status,
                         "per_seed_median_mm": float(np.median(crossed)) if crossed else float("nan"),
                         "per_seed_range_mm": [float(min(crossed)), float(max(crossed))] if crossed else [float("nan")] * 2,
                         "seeds_crossed": len(crossed), "seeds_below_range": sum(s == "below_range" for _, s in seeds),
                         "seeds_never": sum(s == "never" for _, s in seeds)})
        out["crossing"][name] = rows
    return out


def _check(cfg: dict, case: dict, override: dict, seeds: list, tolerance: float, compared=("eps_centred", "eps_tiled")) -> dict:
    """Re-solve ``case`` for ``seeds`` with and without ``override`` and compare the two error
    curves at every patch size: passed if no value moves by more than ``tolerance`` (relative)."""
    base_cfg = copy.deepcopy({k: v for k, v in cfg.items() if k != "sweep"})
    for k, v in case.items():
        set_path(base_cfg, k, copy.deepcopy(v))
    varied_cfg = copy.deepcopy(base_cfg)
    for k, v in override.items():
        set_path(varied_cfg, k, copy.deepcopy(v))
    rows, worst = [], 0.0
    for seed in seeds:
        base, _ = run_seed(base_cfg, seed)
        varied, _ = run_seed(varied_cfg, seed)
        row = {"seed": int(seed), "patch_mm": base["patch_mm"], "n_unknowns": [base["n_unknowns"], varied["n_unknowns"]],
               "seconds": [base["seconds"], varied["seconds"]]}
        for name in compared:
            b, v = np.asarray(base[name], dtype=float), np.asarray(varied[name], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                change = np.where(b > 0, v / b - 1.0, 0.0)
            row[name] = {"base": b.tolist(), "varied": v.tolist(), "relative_change": change.tolist(),
                         "max_abs_change": float(np.max(np.abs(change)))}
            worst = max(worst, row[name]["max_abs_change"])
        row["crossing_mm"] = {name: [base["crossing"][name]["mm"], varied["crossing"][name]["mm"]] for name in compared}
        rows.append(row)
    return {"case": case, "override": override, "tolerance": float(tolerance), "max_abs_change": float(worst),
            "passed": bool(worst <= tolerance), "seeds": rows}


def grid_checks(cfg: dict) -> dict:
    """The checks named in ``fullwave.checks`` (each: a case, an override, how many seeds, and
    whether it gates ``passed``). A check that tests the solver on the same medium (a finer
    grid, a thicker PML) gates; one that re-draws the skull on a finer lattice changes the
    skull model itself (its voxel pitch) and is reported only."""
    from experiments.registry import seeds as seed_list

    ck = cfg["fullwave"].get("checks", {}) or {}
    tol = float(ck.get("tolerance", 0.10))
    out = {}
    for name, spec in ck.items():
        if name == "tolerance" or not spec:
            continue
        seeds = seed_list(cfg)[: int(spec.get("seeds", 1))]
        out[name] = _check(cfg, dict(spec["case"]), dict(spec["override"]), seeds, tol)
        out[name]["gates_pass"] = bool(spec.get("gates", True))
    return out


def e13_fullwave_screen(cfg, outdir: Path, rng) -> dict:
    """Sweep skull kind x thickness over seeds, then the grid checks. Judges no claim."""
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.fullwave_seed")
    groups = [{"cell": c["cell"], "hash": c["hash"], **c["summary"]} for c in sweep["cells"]]
    checks = grid_checks(cfg)
    return {"passed": bool(groups) and all(c["passed"] for c in checks.values() if c["gates_pass"]),
            "bars": list(BARS), "groups": groups, "checks": checks,
            "claims": {}, "supports": [], "refutes": [], "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}
