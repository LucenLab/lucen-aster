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
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, k_max, wavelength
from asterism.units import Q_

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


def e1_psf_metrology(cfg, outdir: Path, rng) -> dict:
    src = Path(cfg["_source"]).parent
    g = cfg["grid"]
    out, seed = {}, int(cfg["array"]["layout_seed"])
    for rel in cfg["operating_points"]:
        op = resolve_config(src / rel)
        ap, lam, focus, na, w_par = operating_point(op, seed)
        half = g["half_width_w_paraxial"] * w_par.to("um").magnitude
        grid = Q_(np.linspace(-half, half, int(g["n_points"])), "um")
        rep = measure_psf(ap, ap, focus, lam, grid, na)
        out[op["name"]] = {
            "w_2way_um": rep.w_2way.to("um").magnitude,
            "w_paraxial_um": rep.w_paraxial.to("um").magnitude,
            "paraxial_discrepancy": rep.paraxial_discrepancy,
            "sidelobe_floor_db": rep.sidelobe_floor_db,
            "k_max_cpmm": k_max(lam, na).magnitude,
            "n_elements": ap.n_elements,
            "aperture_mm": ap.extent.to("mm").magnitude,
        }
        np.savez(outdir / f"psf_{op['name']}.npz", grid_um=grid.magnitude, profile=rep.profile)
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
