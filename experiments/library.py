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
from asterism.constants import L_INDEP
from asterism.forward.psf import measure_psf
from asterism.geometry.na import k_max
from asterism.metrics.discovery import db_needed, db_per_octave, discovery_curve
from asterism.units import Q_

from .forward_data import operating_point, psf_profile
from .registry import resolve_config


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


RHO_AXIS = "noise.rho_agg_db"


def _freeze(v):
    return tuple(_freeze(x) for x in v) if isinstance(v, list) else v


def _ladder_groups(sweep: dict) -> dict:
    """Cells grouped by every swept axis except rho: {axes tuple: [(rho, cell), ...]}."""
    groups: dict = {}
    for c in sweep["cells"]:
        key = tuple(sorted((k, _freeze(v)) for k, v in c["cell"].items() if k != RHO_AXIS))
        groups.setdefault(key, []).append((float(c["cell"][RHO_AXIS]), c))
    return {k: sorted(v, key=lambda t: t[0]) for k, v in groups.items()}


def _claim(quoted: float, measured: float, ci: list, note: str = "") -> dict:
    lo, hi = ci
    agrees = bool(np.isfinite(measured) and np.isfinite(lo) and lo <= quoted <= hi)
    return {"quoted": quoted, "measured": measured, "ci95": ci, "agrees": agrees, "note": note}


def e_ladder_sweep(cfg, outdir: Path, rng, *, floors: bool = False) -> dict:
    """Shared body of E3 and E4: sweep the ladder, fit the octave rate per group, judge claims."""
    from experiments.sweep import run_sweep

    if RHO_AXIS not in cfg.get("sweep", {}):
        raise ValueError(f"{cfg.get('name')}: the sweep must include {RHO_AXIS}")
    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))))
    n_levels = int(cfg["scene"]["n_levels"])
    groups, claims = [], {}
    for key, items in _ladder_groups(sweep).items():
        axes = dict(key)
        rho = np.array([r for r, _ in items])
        ell = np.array([c["summary"]["ell_realised"] for _, c in items], dtype=float)   # (n_rho, n_seeds)
        curve = discovery_curve(ell, rho, n_levels=n_levels)
        gamma = float(axes.get("scene.gamma", cfg["scene"].get("gamma", 0.5)))
        g = {
            "axes": {k: (list(v) if isinstance(v, tuple) else v) for k, v in axes.items()},
            "gamma": gamma,
            "predicted_db_per_octave": {"appendix": db_per_octave(gamma),
                                        "srf_independent": db_per_octave(gamma, conditioning_term=False)},
            "ell_sd": [c["summary"]["ell_realised_sd"] for _, c in items],
            "ceiling_hit_fraction": [c["summary"]["ceiling_hit_fraction"] for _, c in items],
            "mean_abs_error_um": [c["summary"]["mean_abs_error_um"] for _, c in items],
            "cells": [c["hash"] for _, c in items],
            **curve,
        }
        if floors:
            w_um = float(np.mean([r["w_um"] for _, c in items for r in c["records"]]))
            g["instrument_floor_um_measured"] = [w_um / 2.0 ** m for m in curve["mean_ell"]]
            g["instrument_floor_um_formula"] = [w_um / 2.0 ** (r / db_per_octave(gamma)) for r in rho]
            g["margin_to_l_indep_db"] = [float(r - db_needed(Q_(w_um, "um"), L_INDEP[0], gamma)) for r in rho]
        groups.append(g)
        # the reference group judges the octave-rate claims
        kinds = axes.get("scene.kinds", _freeze(cfg["scene"]["kinds"]))
        eps = float(axes.get("calibration.epsilon_cal", cfg["calibration"].get("epsilon_cal", 0.0)))
        if abs(gamma - 0.5) < 1e-9 and eps == 0.0 and tuple(kinds) == ("centroid",):
            claims["C3-octave-rate"] = _claim(db_per_octave(0.5), curve["db_per_level"], curve["db_per_level_ci95"],
                                             f"srf-independent branch {db_per_octave(0.5, conditioning_term=False):.2f} dB; "
                                             f"secondary estimate {curve['db_per_level_secondary']:.2f} dB")
            if floors:
                pass
    if floors:
        # E4's deliverable is the floor-vs-gamma curve at the operating points, not a rate
        # (two rho values cannot give three crossings).
        passed = bool(groups) and all(np.all(np.isfinite(g["instrument_floor_um_measured"])) for g in groups)
    else:
        passed = any(np.isfinite(g["db_per_level"]) for g in groups)
    return {
        "passed": passed,
        "groups": groups,
        "claims": claims,
        "supports": [cid for cid, c in claims.items() if c["agrees"]],
        "refutes": [cid for cid, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
        "violation_allowed": bool(cfg["scene"].get("allow_violation", False)),
        "sweep": {k: v for k, v in sweep.items() if k != "cells"},
        "split_guard": "not built (step 4)",
    }


def e3_depth_vs_snr(cfg, outdir: Path, rng) -> dict:
    return e_ladder_sweep(cfg, outdir, rng)


def e4_gamma_sensitivity(cfg, outdir: Path, rng) -> dict:
    return e_ladder_sweep(cfg, outdir, rng, floors=True)


def _not_built(step):
    def f(cfg, outdir, rng):
        raise NotBuiltYet(f"experiment {cfg['experiment']}", step=step)
    return f


EXPERIMENTS = {
    "E0": e0_invariants,
    "E1": e1_psf_metrology,
    "E2": _not_built(4),
    "E3": e3_depth_vs_snr,
    "E4": e4_gamma_sensitivity,
    "E5": _not_built(4),
    "E6": _not_built(5),
    "E7": _not_built(5),
    "E8": _not_built(4),          # separation violation needs the split guard to mean anything
}
