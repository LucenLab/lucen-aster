"""Experiment bodies E0-E7. Each takes (cfg, outdir, rng) and returns a metrics dict.

E0 and E1 are real (build step 1). E2-E7 raise NotBuiltYet until their step.
A failed pass condition is a RESULT (spec 5): it goes into metrics.json as
``passed: false`` and the run still counts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from asterism import NotBuiltYet
from asterism.forward.psf import measure_psf
from asterism.forward.steering import point_source_matrix
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, k_max, wavelength
from asterism.units import Q_, db_from_amplitude_ratio

from .registry import resolve_config


def operating_point(op: dict, seed: int):
    """(aperture, lam, focus, na, w_paraxial) from an operating-point config."""
    ac = op["acoustics"]
    lam = wavelength(Q_(ac["frequency_mhz"], "MHz"), Q_(ac["sound_speed_m_s"], "m/s"))
    z = Q_(ac["focal_depth_mm"], "mm")
    extent = aperture_from_na(ac["na"], z)
    ap = random_sparse(int(op["array"]["n_elements"]), extent, np.random.default_rng(seed))
    focus = Q_([0.0, 0.0, z.to("um").magnitude], "um")
    return ap, lam, focus, ac["na"], Q_(ac["w_paraxial_um"], "um")


def e0_invariants(cfg, outdir: Path, rng) -> dict:
    args = [sys.executable, "-m", "pytest", *cfg.get("pytest_args", ["-q", "tests"])]
    proc = subprocess.run(args, capture_output=True, text=True, cwd=Path(cfg["_source"]).parents[2])
    (outdir / "pytest.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    return {"passed": proc.returncode == 0, "returncode": proc.returncode,
            "summary": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""}


def psf_profile(ap, lam, focal_depth, na, offsets_um, grid) -> dict:
    """Measured w, sidelobe floor and point-response sensitivity at lateral offsets
    through the focal depth. This is what the local-w separation rule and the
    per-primitive roll-off bookkeeping consume; E1 reports it, forward_data uses it.
    """
    z = focal_depth.to("um").magnitude
    ref = np.linalg.norm(point_source_matrix(ap, ap, Q_([0.0, 0.0, z], "um"), lam))
    w, floor, sens, prof = [], [], [], {}
    for x in offsets_um:
        focus = Q_([float(x), 0.0, z], "um")
        rep = measure_psf(ap, ap, focus, lam, grid, na)
        w.append(float(rep.w_2way.to("um").magnitude))
        floor.append(float(rep.sidelobe_floor_db))
        sens.append(float(db_from_amplitude_ratio(
            np.linalg.norm(point_source_matrix(ap, ap, focus, lam)) / ref)))
        prof[float(x)] = rep.profile
    return {"offsets_um": [float(x) for x in offsets_um], "w_profile_um": w,
            "sidelobe_floor_db_profile": floor, "sensitivity_db": sens, "profiles": prof}


def e1_psf_metrology(cfg, outdir: Path, rng) -> dict:
    src = Path(cfg["_source"]).parent
    g = cfg["grid"]
    out, seed = {}, int(cfg["array"]["layout_seed"])
    half_roi = 1000.0 * float(cfg["scene"]["roi_mm"]) / 2
    offsets = [f * half_roi for f in (-1.0, -2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3, 1.0)]
    for rel in cfg["operating_points"]:
        op = resolve_config(src / rel)
        ap, lam, focus, na, w_par = operating_point(op, seed)
        half = g["half_width_w_paraxial"] * w_par.to("um").magnitude
        grid = Q_(np.linspace(-half, half, int(g["n_points"])), "um")
        rep = measure_psf(ap, ap, focus, lam, grid, na)
        prof = psf_profile(ap, lam, Q_(op["acoustics"]["focal_depth_mm"], "mm"), na, offsets, grid)
        out[op["name"]] = {
            "w_2way_um": rep.w_2way.to("um").magnitude,
            "w_paraxial_um": rep.w_paraxial.to("um").magnitude,
            "paraxial_discrepancy": rep.paraxial_discrepancy,
            "sidelobe_floor_db": rep.sidelobe_floor_db,
            "k_max_cpmm": k_max(lam, na).magnitude,
            "n_elements": ap.n_elements,
            "aperture_mm": ap.extent.to("mm").magnitude,
            "offsets_mm": [x / 1000.0 for x in prof["offsets_um"]],
            "w_profile_um": prof["w_profile_um"],
            "w_worst_um": max(prof["w_profile_um"]),
            "sensitivity_db": prof["sensitivity_db"],
            "sidelobe_floor_db_profile": prof["sidelobe_floor_db_profile"],
        }
        np.savez(outdir / f"psf_{op['name']}.npz", grid_um=grid.magnitude, profile=rep.profile,
                 offsets_um=np.array(prof["offsets_um"]),
                 profiles=np.stack([prof["profiles"][x] for x in prof["offsets_um"]]))
    passed = all(np.isfinite(v["w_2way_um"]) and v["w_2way_um"] > 0 for v in out.values())
    return {"passed": passed, "operating_points": out, "supports": cfg.get("supports", []) if passed else []}


def _not_built(step):
    def f(cfg, outdir, rng):
        raise NotBuiltYet(f"experiment {cfg['experiment']}", step=step)
    return f


EXPERIMENTS = {
    "E0": e0_invariants,
    "E1": e1_psf_metrology,
    "E2": _not_built(4),
    "E3": _not_built(3),
    "E4": _not_built(3),
    "E5": _not_built(4),
    "E6": _not_built(5),
    "E7": _not_built(5),
}
