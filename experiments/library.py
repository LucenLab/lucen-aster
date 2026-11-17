"""Experiment bodies E0-E7. Each takes (cfg, outdir, rng) and returns a metrics dict.

E0-E5 and E8 are real from build steps 1-4, E6 and E7 from step 5.
A failed pass condition is a RESULT (spec 5): it goes into metrics.json as
``passed: false`` and the run still counts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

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


def _listed(claims: dict, cfg: dict) -> dict:
    """A run judges only the claims its config lists under ``supports`` (E3_leak must not
    re-judge C3-octave-rate, E5_helmet_deep must not resolve S4-refit-gain, E2_harmonic has
    no no_pilot arm): everything else a body can compute is dropped here."""
    listed = set(cfg.get("supports", []) or [])
    return {k: v for k, v in claims.items() if k in listed}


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
    claims = _listed(claims, cfg)
    return {
        "passed": passed,
        "groups": groups,
        "claims": claims,
        "supports": [cid for cid, c in claims.items() if c["agrees"]],
        "refutes": [cid for cid, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
        "violation_allowed": bool(cfg["scene"].get("allow_violation", False)),
        "sweep": {k: v for k, v in sweep.items() if k != "cells"},
        "split_guard": bool(cfg["estimator"].get("split_guard", False)),
    }


def e3_depth_vs_snr(cfg, outdir: Path, rng) -> dict:
    return e_ladder_sweep(cfg, outdir, rng)


def e4_gamma_sensitivity(cfg, outdir: Path, rng) -> dict:
    return e_ladder_sweep(cfg, outdir, rng, floors=True)


VARIANT_AXIS = "estimator.variant"


def _per_level_errors(records: list) -> dict:
    """Mean |error| and mean |error| / CRB per ground-truth level over a cell's records."""
    err, ratio = {}, {}
    for r in records:
        truth = np.asarray(r["truth_x_um"])
        for x, e, s in zip(r["peel_x_um"], r["position_error_um"], r["position_std_um"]):
            if not truth.size:
                continue
            lv = int(r["truth_level"][int(np.argmin(np.abs(truth - x)))])
            err.setdefault(lv, []).append(abs(e))
            if s and np.isfinite(s) and s > 0:
                ratio.setdefault(lv, []).append(abs(e) / s)
    return {"abs_error_um": {lv: float(np.mean(v)) for lv, v in sorted(err.items())},
            "error_over_crb": {lv: float(np.mean(v)) for lv, v in sorted(ratio.items())}}


RESIDUE_STOPS = ("residue", "split_guard: residue", "not isolated")
PROJECTION_AXIS = "estimator.project_accepted_gains"


def _residue_stats(records: list) -> dict:
    """How often the peel re-detected its own residue, from per-seed records.

    A seed counts if it accepted at least one false feature (a peel further than w/10 from
    every truth -- which also counts a badly located true source), if the guard rejected a
    candidate as ``residue``, or if the run stopped on a residue rule (guard off, or
    on_reject: stop). The stop reason alone misses the suppress policy, where a rejected
    candidate is masked and an accepted ghost is simply one more peel."""
    false = [int(r["n_false_features"]) for r in records]
    rejected = [sum(1 for v in r.get("guard_verdicts", []) if not v["accept"] and v["reason"] == "residue")
                for r in records]
    stopped = [str(r["stop_reason"]).startswith(RESIDUE_STOPS) for r in records]
    excess = [int(r["n_peeled"]) - int(r["ell_realised"]) for r in records]
    if not records:
        return {"residue_redetection_rate": float("nan"), "false_features_per_seed": float("nan"),
                "excess_peels_per_seed": float("nan"), "guard_residue_rejections_per_seed": float("nan")}
    return {"residue_redetection_rate": float(np.mean([f > 0 or j > 0 or s for f, j, s in zip(false, rejected, stopped)])),
            "false_features_per_seed": float(np.mean(false)),
            "excess_peels_per_seed": float(np.mean(excess)),
            "guard_residue_rejections_per_seed": float(np.mean(rejected))}


def e5_algorithm_variants(cfg, outdir: Path, rng) -> dict:
    """Greedy vs refit vs oracle-position: is the ceiling algorithmic or physical?"""
    from experiments.sweep import run_sweep

    if VARIANT_AXIS not in cfg.get("sweep", {}):
        raise ValueError("E5 needs estimator.variant in the sweep")
    if cfg["estimator"].get("refit", False):
        # ladder.peel_config: refit = estimator.refit or variant == "refit" -- with the base
        # flag on, the greedy cells would run the refit too and the comparison would be empty
        raise ValueError(f"{cfg.get('name')}: estimator.refit must be false when estimator.variant is swept "
                         "(the refit variant turns it on)")
    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))))
    groups: dict = {}
    for c in sweep["cells"]:
        key = tuple(sorted((k, _freeze(v)) for k, v in c["cell"].items() if k != VARIANT_AXIS))
        groups.setdefault(key, {})[c["cell"][VARIANT_AXIS]] = c
    out, claims = [], {}
    for key, by_variant in groups.items():
        axes = {k: (list(v) if isinstance(v, tuple) else v) for k, v in key}
        g = {"axes": axes, "variants": {}}
        for variant, c in by_variant.items():
            recs = c["records"]
            stops = [r["stop_reason"] for r in recs]
            g["variants"][variant] = {
                "hash": c["hash"],
                "ell_mean": c["summary"]["ell_realised_mean"],
                "ell_sd": c["summary"]["ell_realised_sd"],
                **_residue_stats(recs),
                # the oracle branch never enters the peel, so the accepted-gain projection
                # cannot apply to it: its cells are identical along that axis
                "projection_applies": bool(axes.get(PROJECTION_AXIS, cfg["estimator"].get("project_accepted_gains", False))
                                           and variant != "oracle_position"),
                "stop_reasons": {s: stops.count(s) for s in set(stops)},
                "per_level": _per_level_errors(recs),
                "llr": [v["llr"] for r in recs for v in r.get("guard_verdicts", []) if v["llr"] is not None],
            }
        v = g["variants"]
        if "oracle_position" in v:
            for name, item in v.items():
                item["gap_to_oracle"] = float(v["oracle_position"]["ell_mean"] - item["ell_mean"])
        if all(k in v for k in ("greedy", "refit", "oracle_position")):
            gap = v["oracle_position"]["ell_mean"] - v["greedy"]["ell_mean"]
            closed = (v["refit"]["ell_mean"] - v["greedy"]["ell_mean"]) / gap if gap > 1e-9 else float("nan")
            ratios = v["refit"]["per_level"]["error_over_crb"]
            worst = max(ratios.values()) if ratios else float("nan")
            g["share_of_gap_closed_by_refit"] = float(closed)
            g["named_cause"] = (
                "no gap between greedy and oracle: noise / gate limited" if gap <= 0.05 else
                f"bias ceiling: refit closes {100 * closed:.0f} % of the greedy-to-oracle gap ({gap:.2f} levels); "
                + ("the remainder shows |error| > 3 CRB at the deepest levels: undiscovered-source ghosts"
                   if np.isfinite(worst) and worst > 3 else "the remainder sits at the CRB: noise / gate limited"))
        out.append(g)
    # S4: "refit recovers most of the gap" judged at the cell nearest 72 dB, 128 elements, guard on
    cands = [g for g in out if abs(float(g["axes"].get("noise.rho_agg_db", 0)) - 72) < 3
             and int(g["axes"].get("array.n_elements", cfg["array"]["n_elements"])) == 128
             and "share_of_gap_closed_by_refit" in g]
    if cands:
        g = sorted(cands, key=lambda g: not bool(g["axes"].get("estimator.split_guard", False)))[0]
        share = g["share_of_gap_closed_by_refit"]
        claims["S4-refit-gain"] = {"quoted": 9.0, "measured": float(share), "ci95": [float("nan")] * 2,
                                  "agrees": bool(np.isfinite(share) and share >= 0.5),
                                  "note": "measured value is the share of the greedy-to-oracle gap closed by refit at 72 dB; "
                                          f"cause: {g.get('named_cause', '')}"}
    claims = _listed(claims, cfg)
    return {"passed": bool(out), "groups": out, "claims": claims,
            "supports": [k for k, c in claims.items() if c["agrees"]],
            "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
            "violation_allowed": False, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


def e8_separation_violation(cfg, outdir: Path, rng) -> dict:
    """FENCED: what the peel does when primitives are closer than 6 w. Supports nothing."""
    from experiments.sweep import run_sweep

    if not cfg["scene"].get("allow_violation"):
        raise ValueError("E8 requires scene.allow_violation: true")
    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))))
    rows = []
    for c in sweep["cells"]:
        recs = c["records"]
        false_feat, bias, ell = [], [], []
        for r in recs:
            n = r["n_levels"]
            errs = np.asarray(r["position_error_um"], dtype=float)
            tol = r["w_um"] / 10
            false_feat.append(float(np.sum(np.abs(errs) > tol)) / max(n, 1))
            good = errs[np.abs(errs) <= tol]
            if good.size:
                bias.append(float(np.mean(good)))
            ell.append(r["ell_realised"])
        rows.append({"cell": c["cell"], "hash": c["hash"], "separation_w": c["cell"].get("scene.separation_w"),
                     "false_feature_rate": float(np.mean(false_feat)), "position_bias_um": float(np.mean(bias)) if bias else float("nan"),
                     "ell_mean": float(np.mean(ell)), "ell_sd": float(np.std(ell, ddof=1)) if len(ell) > 1 else float("nan"),
                     "stop_reasons": {s: [r["stop_reason"] for r in recs].count(s) for s in {r["stop_reason"] for r in recs}}})
    return {"passed": bool(rows), "rows": rows, "claims": {}, "supports": [], "refutes": [],
            "violation_allowed": True, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


T_AXIS = "noise.integration_s"
ARM_AXIS = "calibration.arm"


def e2_calibration(cfg, outdir: Path, rng) -> dict:
    """Four arms x integration time x drift: is the residue removed, and by what?"""
    from experiments.e2_seed import NUMERIC
    from experiments.sweep import run_sweep

    if ARM_AXIS not in cfg.get("sweep", {}):
        raise ValueError("E2 needs calibration.arm in the sweep")
    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.e2_seed")
    groups: dict = {}
    for c in sweep["cells"]:
        key = tuple(sorted((k, _freeze(v)) for k, v in c["cell"].items() if k != T_AXIS))
        groups.setdefault(key, []).append((float(c["cell"].get(T_AXIS, cfg["noise"]["integration_s"])), c))
    out = []
    for key, items in groups.items():
        items.sort(key=lambda t: t[0])
        g = {"axes": {k: (list(v) if isinstance(v, tuple) else v) for k, v in key},
             "integration_s": [t for t, _ in items], "cells": [c["hash"] for _, c in items],
             "n_pilot_visits": [c["summary"]["n_pilot_visits"] for _, c in items],
             "null_dims": [c["summary"]["null_dims"] for _, c in items]}
        for k in NUMERIC:
            g[k] = {"mean": [c["summary"][k]["mean"] for _, c in items],
                    "ci95": [c["summary"][k]["ci95"] for _, c in items]}
        out.append(g)

    def at_longest(arm, drift=0.0):
        for g in out:
            if g["axes"].get(ARM_AXIS) == arm and float(g["axes"].get("skull.drift_rms", 0.0)) == drift:
                return g
        return None

    claims = {}
    # the quoted schedule figure is for the full integration: read it from the longest-T cell
    # (the first cell is the 3 s one, where the same schedule gives 78.8 - 10 log10(200) dB)
    longest = max(sweep["cells"], key=lambda c: float(c["cell"].get(T_AXIS, cfg["noise"]["integration_s"])))
    rec0 = longest["records"][0]
    claims["C2-arfi-rho-pilot"] = _claim(78.8, rec0["schedule_rho_pilot_db"], [rec0["schedule_rho_pilot_db"] - 1, rec0["schedule_rho_pilot_db"] + 1],
                                         "schedule() from the 8 nm floor with kappa pinned to the design row; the simulated "
                                         "differenced pilot at this patch is reported per group as pilot_rho_agg_db (3 dB lower: "
                                         "on-minus-off doubles the noise)")
    g = at_longest("pilot")
    if g is not None:
        dev, ci = g["sqrt_n_deviation_db"]["mean"][-1], g["sqrt_n_deviation_db"]["ci95"][-1]
        claims["C2-residue-removed"] = _claim(0.0, dev, ci, f"pilot arm, drift 0, {g['integration_s'][-1]:g} s: peak residue above the "
                                              f"noise-only map; leak / level-0 = {g['leak_ratio_db']['mean'][-1]:.1f} dB")
    g = at_longest("no_pilot")
    if g is not None:
        ratio, ci = g["leak_ratio_db"]["mean"][-1], g["leak_ratio_db"]["ci95"][-1]
        claims["C3-eps-cal-p1"] = {"quoted": 1.9e-3, "measured": float(ratio), "ci95": [float(v) for v in ci],
                                   "agrees": bool(np.isfinite(ratio) and ci[1] < 0.0),
                                   "note": f"eps_cal {rec0['eps_cal_config']:g} screen, no pilot, {g['integration_s'][-1]:g} s: "
                                           "measured = clutter leak through the null relative to the level-0 signal (dB); "
                                           "supported only if the leak sits below the source"}
    # E2_harmonic has no no_pilot arm and its pilot cells carry a harmonic: they must not
    # resolve C2-residue-removed
    claims = _listed(claims, cfg)
    return {"passed": bool(out), "groups": out, "claims": claims,
            "supports": [k for k, c in claims.items() if c["agrees"]],
            "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
            "violation_allowed": False, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


GATE_AXIS = "estimator.gate_z_db"


def e6_false_alarm(cfg, outdir: Path, rng) -> dict:
    """K = 0 scenes against the gate: how many features does the peel find in clutter and noise?"""
    from asterism.validate.falsealarm import rate_ci
    from experiments.sweep import run_sweep

    if GATE_AXIS not in cfg.get("sweep", {}):
        raise ValueError(f"E6 needs {GATE_AXIS} in the sweep")
    if int(cfg["scene"]["n_levels"]) != 0:
        raise ValueError("E6 needs an empty scene (scene.n_levels: 0)")
    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))))
    rows = []
    for c in sorted(sweep["cells"], key=lambda c: float(c["cell"][GATE_AXIS])):
        recs = c["records"]
        counts = [int(r["n_peeled"]) for r in recs]          # every peel on an empty scene is a false feature
        peaks = [float(r["residual_snr_db"][0]) for r in recs]
        stops = [r["stop_reason"] for r in recs]
        ci = rate_ci(counts)
        rows.append({"gate_z_db": float(c["cell"][GATE_AXIS]), "hash": c["hash"],
                     "false_features_per_scene": ci["rate"], "ci95": ci["ci95"],
                     "n_scenes": ci["n_scenes"], "n_features": ci["n_features"],
                     "scenes_with_a_feature": float(np.mean([k > 0 for k in counts])),
                     "noise_peak_db": {"mean": float(np.mean(peaks)), "p99": float(np.percentile(peaks, 99)),
                                       "max": float(np.max(peaks))},
                     "stop_reasons": {s: stops.count(s) for s in set(stops)}})
    # the lowest swept gate from which the measured rate stays at or below 1 % per scene. With n
    # scenes and no feature found the upper bound is 3.69 / n, so the bound itself reaches 1 %
    # only from 369 scenes up: the point estimate is what is reported, its interval beside it.
    ok = [r["false_features_per_scene"] <= 0.01 for r in rows]
    first = next((i for i in range(len(rows)) if all(ok[i:])), None)
    operating = float(cfg["estimator"]["gate_z_db"])
    at_gate = next((r for r in rows if abs(r["gate_z_db"] - operating) < 1e-9), None)
    claims = {}
    if at_gate is not None:
        claims["S5-false-feature-rate"] = _claim(
            0.0, at_gate["false_features_per_scene"], at_gate["ci95"],
            f"{at_gate['n_features']} features in {at_gate['n_scenes']} empty scenes at the {operating:g} dB operating gate; "
            f"noise-only map peak {at_gate['noise_peak_db']['mean']:.1f} dB mean, {at_gate['noise_peak_db']['max']:.1f} dB max")
    claims = _listed(claims, cfg)
    return {"passed": at_gate is not None, "rows": rows, "operating_gate_z_db": operating,
            "gate_for_1pct": None if first is None else rows[first]["gate_z_db"],
            "claims": claims,
            "supports": [k for k, c in claims.items() if c["agrees"]],
            "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
            "violation_allowed": False, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


def e7_end_to_end(cfg, outdir: Path, rng) -> dict:
    """Map -> validate -> decode with remount, at each non-rigid deformation amplitude."""
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.e7_seed")
    cell = sweep["cells"][0]                       # no sweep block: one cell, every seed in it
    amps, floors = cell["summary"]["amplitudes"], cell["summary"]["floors"]
    claims = {}
    top = max(floors, key=lambda f: f["deformation_um"]) if floors else None
    if top is not None and abs(top["deformation_um"] - 7.0) < 1e-9:
        claims["E8-floor3-deformation"] = _claim(
            7.0, top["deformation_floor_um"], top["deformation_floor_ci95"],
            "measured = excess RMS shift of validated true features between mounts under a 7 um static non-rigid "
            "deformation, over the 0 um baseline (interval: seeds resampled); within one acquisition the excess is "
            f"{top['within_acquisition_excess_um']:.2f} um (zero-mean motion broadens a primitive without moving it)")
    claims = _listed(claims, cfg)
    base = amps[0] if amps else {}
    return {"passed": bool(amps) and bool(np.isfinite(base.get("decoder_accuracy_heldout_remount", float("nan")))),
            "cell": cell["hash"], "amplitudes": amps, "floors": floors,
            "features_surviving_all_three": [a["features_surviving_all_three_mean"] for a in amps],
            "decoder_accuracy_heldout_remount": [a["decoder_accuracy_heldout_remount"] for a in amps],
            "deformation_floor_um": [f["deformation_floor_um"] for f in floors],
            "claims": claims,
            "supports": [k for k, c in claims.items() if c["agrees"]],
            "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
            "violation_allowed": False, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


def e_scorecard(cfg, outdir: Path, rng) -> dict:
    """S0: a fixed set of scenes, run before and after every estimator change. Judges nothing;
    ``violation_allowed`` keeps it out of the ledger (one case breaks the separation rule on purpose)."""
    from experiments.scorecard import CASE_AXIS
    from experiments.sweep import run_sweep

    if CASE_AXIS not in cfg.get("sweep", {}):
        raise ValueError(f"S0 needs {CASE_AXIS} in the sweep")
    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.scorecard")
    rows = [{"hash": c["hash"], **c["summary"]} for c in sweep["cells"]]
    return {"passed": bool(rows), "rows": rows, "claims": {}, "supports": [], "refutes": [],
            "violation_allowed": True, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


EXPERIMENTS = {
    "E0": e0_invariants,
    "E1": e1_psf_metrology,
    "E2": e2_calibration,
    "E3": e3_depth_vs_snr,
    "E4": e4_gamma_sensitivity,
    "E5": e5_algorithm_variants,
    "E6": e6_false_alarm,
    "E7": e7_end_to_end,
    "E8": e8_separation_violation,
    "S0": e_scorecard,
}
