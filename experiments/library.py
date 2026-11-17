"""Experiment bodies E0-E7. Each takes (cfg, outdir, rng) and returns a metrics dict.

E0-E5 and E8 are real from build steps 1-4, E6 and E7 from step 5.
A failed pass condition is a RESULT (spec 5): it goes into metrics.json as
``passed: false`` and the run still counts.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np

from asterism.constants import L_INDEP
from asterism.forward import skull
from asterism.forward.psf import measure_psf
from asterism.forward.steering import point_source_matrix
from asterism.geometry.na import k_max
from asterism.metrics.discovery import db_needed, db_per_octave, discovery_curve
from asterism.metrics.invariants import phase_dilution_db, rank_ratio
from asterism.report.claims import CLAIMS
from asterism.units import Q_

from .e11_seed import e11_channel_plumbing
from .e12_seed import e12_speckle
from .forward_data import acoustics, build_aperture, operating_point, psf_profile
from .fullwave_seed import e13_fullwave_screen
from .null_cost2d import e14_null_cost_2d
from .registry import resolve_config

QUOTED = {c.id: c.value for c in CLAIMS}          # the appendix number each claim id carries
RANK1_TOL = 1e-15                                 # invariant 1 (spec 6.1)
W_REL_TOL = 0.05                                  # E1: a deterministic width agrees within 5 %
FLOOR_CLAIMS = ("C4-discovery-floor", "D2-helmet-2mhz-floor", "D2-helmet-3mhz-floor", "D2-helmet-1mhz-floor")
S4_MIN_GAP = 0.5                                  # levels: below this there is no depth gap for a refit to close


def e0_invariants(cfg, outdir: Path, rng) -> dict:
    args = [sys.executable, "-m", "pytest", *cfg.get("pytest_args", ["-q", "tests"])]
    proc = subprocess.run(args, capture_output=True, text=True, cwd=Path(cfg["_source"]).parents[2])
    (outdir / "pytest.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    measured = _e7_invariants(cfg, rng)
    claims = _listed(measured.pop("claims"), cfg)
    return {"passed": proc.returncode == 0, "returncode": proc.returncode,
            "summary": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
            **measured, "claims": claims,
            "supports": [k for k, c in claims.items() if c["agrees"]],
            "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])]}


def _e7_invariants(cfg: dict, rng) -> dict:
    """The two E.7 numbers, measured at this config's operating point (invariants.* sets the draws)."""
    inv = cfg.get("invariants", {}) or {}
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    n = ap.n_elements
    z_um, half = float(z.to("um").magnitude), 1000.0 * float(cfg["scene"]["roi_mm"]) / 2
    gain_sigma = float(inv.get("rank1_gain_sigma", 1.0))
    ratios = []
    for _ in range(int(inv.get("rank1_draws", 24))):
        Y = point_source_matrix(ap, ap, Q_([float(rng.uniform(-half, half)), 0.0, z_um], "um"), lam)
        ratios.append(rank_ratio(skull.apply(skull.sample_screen(1, n, n, gain_sigma, rng), Y, 0)))
    worst = float(np.max(ratios))
    claims = {"E7-rank1": {
        "quoted": QUOTED["E7-rank1"], "measured": worst, "ci95": [float(np.min(ratios)), worst],
        "agrees": bool(worst <= RANK1_TOL),
        "note": f"largest s2/s1 over {len(ratios)} point sources across the ROI, each through a fresh screen with unit "
                f"log-normal gain spread ({n} x {n}); agrees if <= {RANK1_TOL:g} (invariant 1): the quoted 1e-16 is the "
                "roundoff floor, not a bound"}}
    Y0 = point_source_matrix(ap, ap, Q_([0.0, 0.0, z_um], "um"), lam)
    sigma_phi = float(np.deg2rad(float(inv.get("phase_sigma_deg", 2.0))))
    draws = int(inv.get("phase_draws", 2000))
    dilution, ci = phase_dilution_db(Y0, sigma_phi, draws, rng)
    gained = skull.apply(skull.sample_screen(1, n, n, float(cfg["skull"]["gain_lognormal_sigma"]), rng), Y0, 0)
    with_gains, _ = phase_dilution_db(gained, sigma_phi, draws, rng)
    claims["E7-phase-dilution"] = _claim(
        QUOTED["E7-phase-dilution"], dilution, list(ci),
        f"{draws} draws of an independent {float(inv.get('phase_sigma_deg', 2.0)):g} deg phase error on every Tx-Rx pair "
        f"of an on-axis point source, read at the matched filter ({n} x {n}, ungained); with this config's element "
        f"gains (log-normal sigma {cfg['skull']['gain_lognormal_sigma']}) the dilution is {with_gains:.1f} dB")
    return {"rank_ratio": {"max": worst, "median": float(np.median(ratios)), "n": len(ratios)},
            "phase_dilution_db": dilution, "phase_dilution_with_gains_db": with_gains, "claims": claims}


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
    # The two width claims quote the paraxial 0.51 lambda / (2 NA); the run measures the two-way
    # FWHM. Until 0.3.0 this body listed its config's claims whenever the widths were finite.
    claims = {}
    for cid, point in (("C1-w-patch", "patch_2mhz_na030"), ("D2-helmet-2mhz-w", "helmet_2mhz_na085")):
        if point in out:
            w = float(out[point]["w_2way_um"])
            claims[cid] = _claim(QUOTED[cid], w, [w * (1 - W_REL_TOL), w * (1 + W_REL_TOL)],
                                 f"measured two-way FWHM at {point} (deterministic; agrees within {100 * W_REL_TOL:g} %); "
                                 f"the quoted figure is the paraxial formula, {out[point]['w_paraxial_um']:.0f} um, "
                                 f"{out[point]['paraxial_discrepancy']:.2f} times narrower")
    claims = _listed(claims, cfg)
    return {"passed": passed, "operating_points": out, "claims": claims,
            "supports": [k for k, c in claims.items() if c["agrees"]],
            "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])]}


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


def _floor_claims(cfg: dict, items: list, rho: np.ndarray, ell: np.ndarray) -> dict:
    """The discovery-floor claims this config lists, judged on the reference group (gamma 0.5,
    eps_cal 0, centroids) at the config's operating SNR: floor = measured w / 2**(mean depth),
    with the seed interval on the depth. A floor is a statement at the ASSUMED gamma; the
    ledger attaches that caveat (claims.resolve)."""
    listed = [c for c in FLOOR_CLAIMS if c in set(cfg.get("supports", []) or [])]
    if not listed:
        return {}
    target = float(cfg["noise"]["rho_agg_db"])
    i = int(np.argmin(np.abs(rho - target)))
    if abs(rho[i] - target) > 1.0:
        return {}
    n_levels = int(cfg["scene"]["n_levels"])
    w_um = float(np.mean([r["w_um"] for r in items[i][1]["records"]]))
    e = ell[i]
    m = float(e.mean())
    half = 1.96 * float(e.std(ddof=1)) / np.sqrt(e.size) if e.size > 1 else float("nan")
    note = (f"measured w {w_um:.0f} um over 2**(mean depth {m:.2f} of {n_levels}) at {rho[i]:g} dB, gamma 0.5 assumed"
            + ("; the ladder is exhausted, so the measured floor is an upper bound" if m > n_levels - 0.25 else ""))
    return {cid: _claim(QUOTED[cid], w_um / 2.0**m, [w_um / 2.0 ** (m + half), w_um / 2.0 ** (m - half)], note) for cid in listed}


def _s4_claim(ell_greedy, ell_refit, ell_oracle, cause: str = "") -> dict:
    """S4, "refit recovers the depth": the share of the greedy-to-oracle gap that the refit
    closes, per-seed paired, with a seed-bootstrap interval. No verdict (measured nan) unless
    there is a gap: at least S4_MIN_GAP levels and two standard errors."""
    g, r, o = (np.asarray(v, dtype=float) for v in (ell_greedy, ell_refit, ell_oracle))
    gap = o - g
    mean = float(gap.mean())
    se = float(gap.std(ddof=1) / np.sqrt(gap.size)) if gap.size > 1 else float("nan")
    if not (mean >= S4_MIN_GAP and mean >= 2 * se):
        return {"quoted": QUOTED["S4-refit-gain"], "measured": float("nan"), "ci95": [float("nan")] * 2, "agrees": False,
                "note": f"no verdict: the greedy-to-oracle gap at 72 dB is {mean:.2f} +- {se:.2f} levels; a verdict needs "
                        f">= {S4_MIN_GAP:g} levels and two standard errors. {cause}".strip()}
    idx = np.random.default_rng(0).integers(0, gap.size, size=(2000, gap.size))
    den = gap[idx].sum(axis=1)
    boot = (r - g)[idx].sum(axis=1)[den > 0] / den[den > 0]
    share = float((r - g).sum() / gap.sum())
    return {"quoted": QUOTED["S4-refit-gain"], "measured": share,
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "agrees": bool(share >= 0.5),
            "note": f"measured = share of the greedy-to-oracle gap ({mean:.2f} +- {se:.2f} levels at 72 dB) closed by the "
                    f"refit, seed-paired; agrees if at least half. {cause}".strip()}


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
        variant = str(axes.get(VARIANT_AXIS, "refit"))     # swept (helmet E3): the refit group is the reference
        if abs(gamma - 0.5) < 1e-9 and eps == 0.0 and tuple(kinds) == ("centroid",) and variant == "refit":
            claims["C3-octave-rate"] = _claim(db_per_octave(0.5), curve["db_per_level"], curve["db_per_level_ci95"],
                                             f"srf-independent branch {db_per_octave(0.5, conditioning_term=False):.2f} dB; "
                                             f"secondary estimate {curve['db_per_level_secondary']:.2f} dB")
            claims.update(_floor_claims(cfg, items, rho, ell))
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
    """Per ground-truth level over a cell's records: how often the level is located (a peel
    within w/10 of it, each truth claimed once), the error of the peel that located it (RMS,
    median, and RMS in units of its CRB), and how many false features sit nearest to it.

    Before 0.4.0 this averaged |error| over every peel by the level of the nearest truth, false
    features included, so one ghost 20 mm from a level-0 source read as "level 0: 900 um"."""
    hit, n, err, ratio, false = {}, {}, {}, {}, {}
    for r in records:
        truth = np.asarray(r["truth_x_um"], dtype=float)
        if not truth.size:
            continue
        levels = [int(v) for v in r["truth_level"]]
        tol = float(r["w_um"]) / 10
        claimed = set()
        for lv in levels:
            n[lv] = n.get(lv, 0) + 1
        for x, s in zip(r["peel_x_um"], r["position_std_um"]):
            j = int(np.argmin(np.abs(truth - x)))
            lv, e = levels[j], float(x - truth[j])
            if abs(e) <= tol and j not in claimed:
                claimed.add(j)
                hit[lv] = hit.get(lv, 0) + 1
                err.setdefault(lv, []).append(e)
                if s and np.isfinite(s) and s > 0:
                    ratio.setdefault(lv, []).append(e / s)
            else:
                false[lv] = false.get(lv, 0) + 1
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))          # noqa: E731
    return {"located": {lv: hit.get(lv, 0) / n[lv] for lv in sorted(n)},
            "rms_error_um": {lv: rms(v) for lv, v in sorted(err.items())},
            "median_abs_error_um": {lv: float(np.median(np.abs(v))) for lv, v in sorted(err.items())},
            "error_over_crb": {lv: rms(v) for lv, v in sorted(ratio.items())},
            "false_per_seed": {lv: false.get(lv, 0) / len(records) for lv in sorted(n)}}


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
                "ell": c["summary"]["ell_realised"],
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
                + ("located features sit more than 3 CRB (RMS) from the truth at some level: a bias remains"
                   if np.isfinite(worst) and worst > 3 else "located features sit at their CRB: noise / gate limited"))
        out.append(g)
    # S4: "refit recovers most of the gap" judged at the cell nearest 72 dB, 128 elements, guard on
    cands = [g for g in out if abs(float(g["axes"].get("noise.rho_agg_db", 0)) - 72) < 3
             and int(g["axes"].get("array.n_elements", cfg["array"]["n_elements"])) == 128
             and "share_of_gap_closed_by_refit" in g]
    if cands:
        g = sorted(cands, key=lambda g: not bool(g["axes"].get("estimator.split_guard", False)))[0]
        v = g["variants"]
        claims["S4-refit-gain"] = _s4_claim(v["greedy"]["ell"], v["refit"]["ell"], v["oracle_position"]["ell"],
                                            cause=f"cause: {g.get('named_cause', '')}")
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
    # The no-pilot arm (the true screen off by eps_cal): how far the clutter that leaks through
    # the null sits from the level-0 source. Until 0.4.0 this stood in for C3-eps-cal-p1
    # ("supported if the leak is below the source"); that claim is about a 5 um position floor
    # and is judged as written by E9_eps_floor. The number stays here as a measurement.
    g = at_longest("no_pilot")
    no_pilot = None
    if g is not None:
        no_pilot = {"eps_cal": rec0["eps_cal_config"], "integration_s": g["integration_s"][-1],
                    "leak_ratio_db": g["leak_ratio_db"]["mean"][-1], "ci95": g["leak_ratio_db"]["ci95"][-1]}
    # E2_harmonic has no no_pilot arm and its pilot cells carry a harmonic: they must not
    # resolve C2-residue-removed
    claims = _listed(claims, cfg)
    return {"passed": bool(out), "groups": out, "claims": claims, "no_pilot_leak": no_pilot,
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
    """Map -> validate -> decode with remount, at each non-rigid deformation amplitude, for
    every estimator variant in the sweep (greedy and refit side by side: without the refit the
    map's own scatter hides the deformation it is asked to show).

    Judges no claim: the deformation amplitude is an input (ledger kind ``input``), and what is
    measured between mounts is what was put in. The top-level ``amplitudes`` / ``floors`` are
    those of the reference variant: refit where it was run, else the first cell."""
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.e7_seed")
    variants = {}
    for c in sweep["cells"]:
        name = str(c["cell"].get(VARIANT_AXIS, cfg["estimator"].get("variant", "greedy")))
        variants[name] = {"cell": c["hash"], "axes": c["cell"], "amplitudes": c["summary"]["amplitudes"],
                          "floors": c["summary"]["floors"]}
    ref = "refit" if "refit" in variants else next(iter(variants))
    amps, floors = variants[ref]["amplitudes"], variants[ref]["floors"]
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
            "reference_variant": ref, "cell": variants[ref]["cell"], "variants": variants,
            "amplitudes": amps, "floors": floors,
            "features_surviving_all_three": [a["features_surviving_all_three_mean"] for a in amps],
            "decoder_accuracy_heldout_remount": [a["decoder_accuracy_heldout_remount"] for a in amps],
            "deformation_floor_um": [f["deformation_floor_um"] for f in floors],
            "claims": claims,
            "supports": [k for k, c in claims.items() if c["agrees"]],
            "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
            "violation_allowed": False, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


def _cell(cells: list, **want):
    """The one cell whose swept axes (or, failing those, config defaults in ``want``) match."""
    def ok(c):
        return all((abs(float(c["axes"].get(k, v)) - float(v)) < 1e-9 * max(1.0, abs(float(v)))) if isinstance(v, (int, float))
                   else _freeze(c["axes"].get(k, v)) == _freeze(v) for k, v in want.items())
    hit = [c for c in cells if ok(c)]
    return hit[0] if len(hit) == 1 else None


PARITY_TOL_DB = 0.1          # "costs 0.00 dB": agrees if the worst cost across the ROI is under a tenth of a dB
EPS_FLOOR_UM = 5.0           # C.3.3: "reaching 5 um needs eps_cal = 1.9e-3 at p = 1"
EPS_P1 = 1.9e-3


def e9_isolated(cfg, outdir: Path, rng) -> dict:
    """One primitive alone: centroid precision, the calibration floor, the cost of unknown
    contrast and width (experiments/e9_isolated.py). The rule each claim is judged by is fixed
    here, before any run:

    C4-centroid-precision   the quoted 1.57 um lies inside the 95 % seed interval of the RMS
                            error of an on-axis centroid at 48.3 dB (two-sided).
    C3-eps-cal-p1           at eps_cal = 1.9e-3, with the 8 nm clutter and the leak projection,
                            at least 95 % of the seeds locate the source and the upper end of
                            the RMS interval is under 5 um (one-sided: the claim is that this
                            calibration is ENOUGH). The arm without the projection is in the note.
    C3-parity-zero-cost     over edge positions across the ROI at the operating point, the cost
                            of unknown real contrast and width on the position CRB, after the
                            null, is under 0.1 dB at its worst (mean over screens)."""
    from experiments.sweep import run_sweep

    mode = str(cfg["e9"]["mode"])
    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.e9_isolated")
    cells = [{"axes": c["cell"], "hash": c["hash"], **c["summary"]} for c in sweep["cells"]]
    claims = {}
    if mode == "precision":
        ref = _cell(cells, **{"e9.x_mm": 0.0, "scene.kinds": ["centroid"]})
        if ref is not None and abs(float(cfg["noise"]["rho_agg_db"]) - 48.3) < 1.0:
            claims["C4-centroid-precision"] = _claim(
                QUOTED["C4-centroid-precision"], ref["rms_error_um"], ref["rms_error_ci95"],
                f"RMS error of one centroid within 0.5 mm of the axis at {cfg['noise']['rho_agg_db']:g} dB over "
                f"{ref['n_seeds']} seeds ({100 * ref['located_fraction']:.0f} % located; RMS / CRB {ref['rms_over_crb']:.2f}); "
                "the quoted figure is 0.62 w / rho with the paraxial w = 654 um")
    elif mode == "eps_floor":
        top = max(int(c["axes"].get("estimator.leak_projection", 0)) for c in cells)
        ref = _cell(cells, **{"calibration.epsilon_cal": EPS_P1, "clutter.amplitude_nm": 8.0, "estimator.leak_projection": top})
        bare = _cell(cells, **{"calibration.epsilon_cal": EPS_P1, "clutter.amplitude_nm": 8.0, "estimator.leak_projection": 0})
        if ref is not None and top > 0:
            ok = bool(ref["located_fraction"] >= 0.95 and ref["rms_error_ci95"][1] <= EPS_FLOOR_UM)
            claims["C3-eps-cal-p1"] = {
                "quoted": QUOTED["C3-eps-cal-p1"], "measured": ref["rms_error_um"], "ci95": ref["rms_error_ci95"], "agrees": ok,
                "note": f"measured = RMS position error (um) of one on-axis centroid at eps_cal {EPS_P1:g}, "
                        f"{cfg['noise']['rho_agg_db']:g} dB, 8 nm clutter, leak projection {top} "
                        f"({100 * ref['located_fraction']:.0f} % of {ref['n_seeds']} seeds located); agrees if >= 95 % are "
                        f"located and the interval ends under {EPS_FLOOR_UM:g} um"
                        + (f". Without the projection {100 * bare['located_fraction']:.0f} % are located"
                           + (f" at {bare['rms_error_um']:.2f} um RMS" if np.isfinite(bare["rms_error_um"]) else "")
                           if bare is not None else "")}
    elif mode == "parity":
        ref = _cell(cells, **{"array.kind": str(cfg["array"].get("kind", "random_sparse")),
                              "skull.gain_lognormal_sigma": float(cfg["skull"]["gain_lognormal_sigma"])})
        if ref is not None:
            edge = [r for r in ref["rows"] if r["kind"] == "boundary"]
            cost = np.array([r["cost_db"]["contrast_and_width"] for r in edge])
            full = np.array([r["cost_db"]["complex_contrast_and_width"] for r in edge])
            i = int(np.argmax(cost))
            on_axis = min(edge, key=lambda r: abs(r["x_um"]))
            claims["C3-parity-zero-cost"] = {
                "quoted": QUOTED["C3-parity-zero-cost"], "measured": float(cost.max()),
                "ci95": [float(cost.min()), float(cost.max())], "agrees": bool(cost.max() <= PARITY_TOL_DB),
                "note": f"measured = worst cost (dB) of unknown real contrast and width on the position CRB of an edge after "
                        f"the null, over {len(edge)} positions across the ROI (interval: least to worst; worst at "
                        f"{edge[i]['x_um'] / 1000:g} mm; on axis {on_axis['cost_db']['contrast_and_width']:.2f} dB), mean over "
                        f"{ref['n_seeds']} screens; agrees if <= {PARITY_TOL_DB:g} dB. With the complex amplitude the "
                        f"harness fits (unknown carrier phase) the cost is {full.min():.1f} to {full.max():.1f} dB"}
    elif mode != "width":                      # width: bounds only, nothing to judge
        raise ValueError(f"unknown e9.mode {mode!r}")
    claims = _listed(claims, cfg)
    return {"passed": bool(cells), "mode": mode, "cells": cells, "claims": claims,
            "supports": [k for k, c in claims.items() if c["agrees"]],
            "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
            "violation_allowed": False, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


def e3_conditions(cfg, outdir: Path, rng) -> dict:
    """A ladder under one changed condition of the forward model or of what the estimator
    assumes (source drift, clutter that decorrelates, a null with the wrong band limit or the
    wrong period, another clutter level): per cell, the depth, the false features, where each
    level was located and how well, and how much clutter came through the null. No rate is
    fitted and no claim is judged: these runs say which conclusions depend on an idealisation."""
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))))
    cells = []
    for c in sweep["cells"]:
        recs = c["records"]
        stops = [r["stop_reason"] for r in recs]
        leak = [r["clutter_leak_snr_db"] for r in recs if np.isfinite(r["clutter_leak_snr_db"])]
        gammas = [r["implied_gamma"] for r in recs if r.get("implied_gamma") is not None]
        cells.append({"axes": c["cell"], "hash": c["hash"],
                      "implied_gamma": float(np.mean(gammas)) if gammas else None,
                      "ell_mean": c["summary"]["ell_realised_mean"], "ell_sd": c["summary"]["ell_realised_sd"],
                      "n_levels": c["summary"]["n_levels"],
                      **_residue_stats(recs),
                      "per_level": _per_level_errors(recs),
                      "clutter_leak_snr_db_mean": float(np.mean(leak)) if leak else float("-inf"),
                      "n_clutter_modes": int(np.mean([r["n_clutter_modes"] for r in recs])),
                      "null_loss_db_level0": c["summary"]["mean_null_loss_db_level0"],
                      "stop_reasons": {s: stops.count(s) for s in set(stops)}})
    return {"passed": bool(cells) and all(np.isfinite(c["ell_mean"]) for c in cells), "cells": cells,
            "claims": {}, "supports": [], "refutes": [], "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


def e10_calibrated_ladder(cfg, outdir: Path, rng) -> dict:
    """The chain as it would run (experiments/e10_seed.py): the screen solved from pilots, the
    null built from it, what the estimator then does about the screen error that is left, and
    the ladder peeled on the same data. Per cell: depth, false features, the calibration error
    the pilots delivered and the one the peel ran with. Judges no claim."""
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.e10_seed")
    cells = [{"axes": c["cell"], "hash": c["hash"], **c["summary"], "per_level": _per_level_errors(c["records"])}
             for c in sweep["cells"]]
    return {"passed": bool(cells) and all(np.isfinite(c["ell_realised_mean"]) for c in cells), "cells": cells,
            "claims": {}, "supports": [], "refutes": [], "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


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
    "E3C": e3_conditions,
    "E4": e4_gamma_sensitivity,
    "E5": e5_algorithm_variants,
    "E6": e6_false_alarm,
    "E7": e7_end_to_end,
    "E8": e8_separation_violation,
    "E9": e9_isolated,
    "E10": e10_calibrated_ladder,
    "E11": e11_channel_plumbing,
    "E12": e12_speckle,
    "E13": e13_fullwave_screen,
    "E14": e14_null_cost_2d,
    "S0": e_scorecard,
}

# Tracks keep their bodies out of this file: experiments/bodies_<track>.py holds
# BODIES = {"E21": fn(cfg, outdir, rng) -> metrics, ...} and is picked up here if it exists.
# An id may be registered once; a track module that fails to import is an error, not a skip.
TRACK_MODULES = ("bodies_tissue", "bodies_mismatch", "bodies_skull", "bodies_geometry", "bodies_recordings",
                 "bodies_rehearsal")


def _register_tracks(registry: dict, modules=TRACK_MODULES, package: str = "experiments") -> dict:
    for name in modules:
        full = f"{package}.{name}"
        try:
            bodies = importlib.import_module(full).BODIES
        except ModuleNotFoundError as e:
            if e.name != full:
                raise
            continue
        clash = sorted(set(bodies) & set(registry))
        if clash:
            raise ValueError(f"{full} registers {clash}, already taken")
        registry.update(bodies)
    return registry


_register_tracks(EXPERIMENTS)
