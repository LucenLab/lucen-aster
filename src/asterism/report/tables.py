"""Regenerate every appendix table from measured results (spec 7).

One function per table. Each reads results/<hash>/metrics.json for the runs
the claim ledger points to; a table that cannot be regenerated prints
``unsupported`` in the cell rather than the appendix number.

A run is found by the experiment config's ``name`` (the newest package version wins when a
config was run more than once); the ledger column is :func:`claims.resolve` for the row's
claim, so a number can be measured and its claim still read ``refuted`` or ``unsupported``.
Every measured cell carries its run hash. Nothing here is called a resolution: w is the
measured two-way width, a floor is w / 2**ell, and the biological cap is a separate input.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from ..constants import L_INDEP
from ..metrics.precision import precision_table
from . import claims

ROOT = Path(__file__).resolve().parents[3]
UNSUPPORTED = "unsupported"
OPERATING_POINTS = ("patch_2mhz_na030", "helmet_2mhz_na085", "helmet_3mhz_na085", "helmet_1mhz_na090_deep")
D2_FLOOR_CLAIMS = {"patch_2mhz_na030": "C4-discovery-floor", "helmet_2mhz_na085": "D2-helmet-2mhz-floor",
                   "helmet_3mhz_na085": "D2-helmet-3mhz-floor", "helmet_1mhz_na090_deep": "D2-helmet-1mhz-floor"}
# the E3 config run AT each operating point, and the aggregate SNR the appendix quotes its floor at
D2_E3_RUNS = {"patch_2mhz_na030": ("E3_depth_vs_snr", 48.0), "helmet_2mhz_na085": ("E3_helmet_2mhz", 62.8),
              "helmet_3mhz_na085": ("E3_helmet_3mhz", 62.8), "helmet_1mhz_na090_deep": ("E3_helmet_1mhz_deep", 62.8)}


# ---- finding runs -------------------------------------------------------------------------

def _version(run_dir: Path) -> tuple:
    try:
        for line in (run_dir / "env.txt").read_text(encoding="utf-8").splitlines():
            if line.startswith("asterism "):
                return tuple(int(p) for p in line.split()[1].split("."))
    except (OSError, ValueError):
        pass
    return (0,)


def pick(results: Path, name: str):
    """(hash, metrics) of the newest run of the config called ``name`` that has not been
    superseded (results/SUPERSEDED.yaml), or None."""
    best = None
    gone = claims.superseded(Path(results))
    for f in sorted(Path(results).glob("*/metrics.json")):
        if f.parent.name in gone:
            continue
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if m.get("name") == name:
            key = (_version(f.parent), f.parent.name)
            if best is None or key > best[0]:
                best = (key, f.parent.name, m)
    return None if best is None else (best[1], best[2])


def _ledger(results: Path, claim_id: str, reading: str = "as_written") -> str:
    claim = next(c for c in claims.CLAIMS if c.id == claim_id)
    return claims.resolve(claim, Path(results), reading=reading)


def _acoustics(name: str) -> tuple:
    """(frequency in MHz, NA) of an operating-point config, or (nan, nan)."""
    out = {}
    for path in (ROOT / "configs" / "base.yaml", ROOT / "configs" / f"{name}.yaml"):
        try:
            out.update((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("acoustics", {}))
        except OSError:
            pass
    return float(out.get("frequency_mhz", "nan")), float(out.get("na", "nan"))


# ---- formatting ---------------------------------------------------------------------------

def _num(x, digits: int = 1, unit: str = "") -> str:
    if x is None or not np.isfinite(x):
        return UNSUPPORTED
    return f"{x:.{digits}f}{' ' + unit if unit else ''}"


def _ci(ci, digits: int = 2) -> str:
    return f"{ci[0]:.{digits}f} to {ci[1]:.{digits}f}" if ci is not None and np.all(np.isfinite(ci)) else "no interval"


def _table(title: str, header: list, rows: list, notes: list | None = None) -> str:
    out = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if notes:
        out += [""] + [f"- {n}" for n in notes]
    return "\n".join(out)


# ---- shared readers -----------------------------------------------------------------------

def _reference_group(metrics: dict, kinds=("centroid",)):
    """The gamma 0.5, eps_cal 0 group of an E3 run with the given scene kinds, or None."""
    for g in metrics.get("groups", []):
        a = g.get("axes", {})
        if (abs(float(a.get("scene.gamma", g.get("gamma", 0.5))) - 0.5) < 1e-9
                and float(a.get("calibration.epsilon_cal", 0.0)) == 0.0
                and tuple(a.get("scene.kinds", ["centroid"])) == tuple(kinds)
                and str(a.get("estimator.variant", "refit")) == "refit"):      # swept: the refit group
            return g
    return None


def _at_rho(group: dict, rho: float, key: str, tol: float = 1.0):
    r = np.asarray(group["rho_db"], dtype=float)
    i = int(np.argmin(np.abs(r - rho)))
    return (float(group[key][i]), float(r[i])) if abs(r[i] - rho) <= tol else (float("nan"), float("nan"))


def _precision_point(table: dict, kinds, rho: float, tol: float = 1.0):
    for p in table["points"]:
        c = p["cell"]
        if (abs(float(c.get("scene.gamma", 0.5)) - 0.5) < 1e-9 and float(c.get("calibration.epsilon_cal", 0.0)) == 0.0
                and tuple(c.get("scene.kinds", ["centroid"])) == tuple(kinds) and abs(p["rho_agg_db"] - rho) <= tol):
            return p
    return None


def _isolated(metrics: dict, kind: str) -> dict:
    """{x in mm: cell} of an E9_centroid run for primitives of ``kind``."""
    return {float(c["axes"].get("e9.x_mm", 0.0)): c for c in metrics.get("cells", [])
            if c.get("kind") == kind and "rms_error_um" in c}


def _drift_tolerated(metrics: dict, rho: float) -> float:
    """The largest total drift (um over the acquisition) of an E3_drift run at which the ladder
    is what it is without drift: depth within 0.1 level and at most 0.25 more false features
    per seed. nan if no cell qualifies."""
    cells = [c for c in metrics.get("cells", []) if abs(float(c["axes"].get("noise.rho_agg_db", 0.0)) - rho) < 1.0]
    base = next((c for c in cells if float(c["axes"]["motion.drift_um_per_s"]) == 0.0), None)
    if base is None:
        return float("nan")
    ok = [600.0 * float(c["axes"]["motion.drift_um_per_s"]) for c in cells
          if c["ell_mean"] >= base["ell_mean"] - 0.1 and c["false_features_per_seed"] <= base["false_features_per_seed"] + 0.25]
    return max(ok) if ok else float("nan")


def _e1_point(results: Path, name: str):
    e1 = pick(results, "E1_psf_metrology")
    if e1 is None or name not in e1[1].get("operating_points", {}):
        return None, None
    return e1[0], e1[1]["operating_points"][name]


# ---- the four tables ----------------------------------------------------------------------

def table_c1_operating_points(results: Path) -> str:
    """C.1: f, NA, measured w_2way, k_max, paraxial discrepancy -- from E1."""
    rows = []
    for name in OPERATING_POINTS:
        f_mhz, na = _acoustics(name)
        h, op = _e1_point(results, name)
        if op is None:
            rows.append([name, _num(f_mhz, 2), _num(na, 2)] + [UNSUPPORTED] * 4 + ["-"])
        else:
            rows.append([name, _num(f_mhz, 2), _num(na, 2), _num(op["w_paraxial_um"], 0), _num(op["w_2way_um"], 0),
                         _num(op["paraxial_discrepancy"], 2), _num(op["k_max_cpmm"], 2), f"`{h}`"])
    return _table("C.1 Operating points (E1)",
                  ["operating point", "f (MHz)", "NA", "w paraxial (um)", "w measured (um)", "measured / paraxial",
                   "k_max (cycles/mm)", "run"], rows,
                  [f"Ledger: C1-w-patch -> {_ledger(results, 'C1-w-patch')}; D2-helmet-2mhz-w -> "
                   f"{_ledger(results, 'D2-helmet-2mhz-w')}. The appendix quotes the paraxial width; every other table "
                   "here uses the measured one."])


def table_c4_quotable_numbers(results: Path) -> str:
    """C.4: boundary / centroid precision, discovery floor -- from E3, with gamma attached."""
    e3 = pick(results, "E3_depth_vs_snr")
    header = ["quantity", "appendix", "measured", "basis", "ledger", "run"]
    quoted = [("boundary position precision (10 mm border)", "0.32 um", "C4-boundary-precision"),
              ("isolated-source centroid precision", "1.57 um", "C4-centroid-precision"),
              ("recursion discovery floor (ell = 4)", "41 um", "C4-discovery-floor")]
    if e3 is None:
        return _table("C.4 Quotable numbers (E3)", header,
                      [[q, a, UNSUPPORTED, "no E3 run", _ledger(results, cid), "-"] for q, a, cid in quoted])
    h, m = e3
    table = precision_table(Path(results) / h)
    run = f"`{h}`"
    rows = []
    p = _precision_point(table, ("centroid", "boundary", "blob"), 48.0)
    b = (p or {}).get("kinds", {}).get("boundary")
    rows.append([quoted[0][0], quoted[0][1],
                 UNSUPPORTED if not b or not b["n"] else f"{b['rms_um']:.2f} um RMS (CRB {b['crb_um']:.2f}, n = {b['n']})",
                 "50 um edges in a mixed-kind 6-level ladder at 48 dB, not a 10 mm border", _ledger(results, quoted[0][2]), run])
    p = _precision_point(table, ("centroid",), 48.0)
    c = (p or {}).get("kinds", {}).get("centroid", {}).get("level0")
    e9 = pick(results, "E9_centroid")
    lone = _isolated(e9[1], "centroid") if e9 is not None else {}
    if 0.0 in lone:
        on = lone[0.0]
        off = "; ".join(f"{lone[x]['rms_error_um']:.2f} um at {x:g} mm" for x in sorted(lone) if x != 0.0)
        rows.append([quoted[1][0], quoted[1][1],
                     f"{on['rms_error_um']:.2f} um RMS on axis (95 % {_ci(on['rms_error_ci95'])}; CRB {on['crb_rms_um']:.2f})"
                     + (f"; {off}" if off else ""),
                     f"one isolated centroid at 48.3 dB, {on['n_seeds']} seeds per position"
                     + (f" (in a 6-level ladder the level-0 centroid is at {c['rms_um']:.2f} um: the other sources' ghosts)"
                        if c and c["n"] else ""),
                     _ledger(results, quoted[1][2]), f"`{e9[0]}`"])
    else:
        rows.append([quoted[1][0], quoted[1][1],
                     UNSUPPORTED if not c or not c["n"] else f"{c['rms_um']:.2f} um RMS (CRB {c['crb_um']:.2f}, n = {c['n']})",
                     "level-0 centroid of a 6-level ladder at 48 dB, not an isolated source", _ledger(results, quoted[1][2]), run])
    g = _reference_group(m)
    if g is None:
        rows.append([quoted[2][0], quoted[2][1], UNSUPPORTED, "no gamma 0.5 centroid group", _ledger(results, quoted[2][2]), run])
    else:
        ell, rho = _at_rho(g, 48.0, "mean_ell")
        w = (p or {}).get("w_um", float("nan"))
        rows.append([quoted[2][0], quoted[2][1],
                     UNSUPPORTED if not (np.isfinite(ell) and np.isfinite(w)) else f"{w / 2.0**ell:.0f} um (mean ell {ell:.2f} at {rho:g} dB, measured w {w:.0f} um)",
                     f"gamma 0.5 assumed; measured {g['db_per_level']:.2f} dB/level (95 % {_ci(g['db_per_level_ci95'])}) "
                     "against the appendix's 12.04", _ledger(results, quoted[2][2]), run])
    return _table("C.4 Quotable numbers (E3, E9; 2 MHz, NA 0.30, 48 dB)", header, rows,
                  ["Ladder precision is the RMS error of correctly localised peels by the kind of the true primitive "
                   "(metrics.precision.precision_table). The isolated-source figure is E9_centroid's and is the one the "
                   "ledger judges; the boundary figure needs a border of finite length, which needs two lateral dimensions."])


def table_d2_resolution_and_floor(results: Path) -> str:
    """D.2: four operating points -- from E1 + E3, with gamma attached."""
    e4 = pick(results, "E4_gamma_sensitivity")
    rows, missing = [], []
    for name in OPERATING_POINTS:
        f_mhz, na = _acoustics(name)
        h1, op = _e1_point(results, name)
        w = _num(op["w_2way_um"], 0) + f" (`{h1}`)" if op else UNSUPPORTED
        floor = UNSUPPORTED
        run_name, rho_quoted = D2_E3_RUNS[name]
        e3 = pick(results, run_name)
        if e3 is None:
            missing.append(name)
        elif op:
            g = _reference_group(e3[1])
            ell, rho = _at_rho(g, rho_quoted, "mean_ell") if g else (float("nan"), float("nan"))
            if np.isfinite(ell):
                n_levels = len(g.get("levels", []))
                bound = " or finer: the ladder is exhausted" if n_levels and ell > n_levels - 0.25 else ""
                floor = (f"{op['w_2way_um'] / 2.0**ell:.1f} um{bound} (mean ell {ell:.2f} of {n_levels} at {rho:g} dB, "
                         f"gamma 0.5; `{e3[0]}`)")
        rows.append([name, _num(f_mhz, 2), _num(na, 2), w, floor, _ledger(results, D2_FLOOR_CLAIMS[name])])
    notes = ["A discovery floor is w / 2**(mean ell) from an E3 run AT that operating point"
             + (f"; none yet for {', '.join(missing)}." if missing else ", with the refit where the variant was swept.")]
    if e4 is not None:
        gs = sorted(e4[1]["groups"], key=lambda g: g["gamma"])
        lo, hi = gs[0], gs[-1]
        i = int(np.argmin(np.abs(np.asarray(lo["rho_db"]) - 48.3)))
        notes.append(f"Gamma dependence at the patch (E4 `{e4[0]}`, {lo['rho_db'][i]:g} dB): floor "
                     f"{lo['instrument_floor_um_measured'][i]:.0f} um at gamma {lo['gamma']:g} to "
                     f"{hi['instrument_floor_um_measured'][i]:.0f} um at gamma {hi['gamma']:g}.")
    return _table("D.2 Width and discovery floor at the four operating points (E1 + E3)",
                  ["operating point", "f (MHz)", "NA", "w measured (um)", "discovery floor", "floor claim in the ledger"], rows, notes)


def table_e8_binding_floors(results: Path) -> str:
    """E.8: which floor binds -- from E2, E3, E7."""
    e2, e3, e7 = pick(results, "E2_calibration"), pick(results, "E3_depth_vs_snr"), pick(results, "E7_end_to_end")
    rows = []
    # 1 non-averaging residue
    measured, run = UNSUPPORTED, "-"
    if e2 is not None:
        def arm(name):
            for g in e2[1]["groups"]:
                if g["axes"].get("calibration.arm") == name and float(g["axes"].get("skull.drift_rms", 0.0)) == 0.0:
                    return g
            return None
        pilot, both = arm("pilot"), arm("pilot_leak")
        if pilot and both:
            measured = (f"deviation from sqrt(N) at {pilot['integration_s'][-1]:g} s: pilot alone "
                        f"{pilot['sqrt_n_deviation_db']['mean'][-1]:+.1f} dB, pilot + leak projection "
                        f"{both['sqrt_n_deviation_db']['mean'][-1]:+.1f} dB")
            run = f"`{e2[0]}`"
    rows.append(["1", "non-averaging residue (before ARFI)", "66 um; removed by C.2", measured, _ledger(results, "C2-residue-removed"), run])
    # 2 and 3 from E7
    within, floor, run = UNSUPPORTED, UNSUPPORTED, "-"
    if e7 is not None and e7[1].get("floors"):
        fl = sorted(e7[1]["floors"], key=lambda f: f["deformation_um"])
        top = fl[-1]
        within = (f"excess position error {top['within_acquisition_excess_um']:.2f} um under {top['deformation_um']:g} um "
                  f"zero-mean motion (95 % {_ci(top['within_acquisition_excess_ci95'])})")
        key = "deformation_floor_precise" if "deformation_floor_precise_um" in top else "deformation_floor"
        floor = "; ".join(f"{f[key + '_um']:.1f} um at {f['deformation_um']:g} um (95 % {_ci(f[key + '_ci95'], 1)})"
                          for f in fl if f["deformation_um"] > 0)
        if key.endswith("precise"):
            floor += " between mounts, on features the map located to under 3 um, after registering each mount's rigid offset"
        run = f"`{e7[0]}`"
    drift = pick(results, "E3_drift")
    if drift is not None:
        lo, hi = _drift_tolerated(drift[1], 48.3), _drift_tolerated(drift[1], 72.0)
        if np.isfinite(lo) and np.isfinite(hi):
            within = ((within + "; " if within != UNSUPPORTED else "")
                      + f"rigid drift leaves the ladder as it is up to {lo:g} um over the acquisition at 48 dB and {hi:g} um at "
                        f"72 dB, and not beyond (`{drift[0]}`)")
    rows.append(["2", "intra-acquisition source motion", "irrelevant for p = 1", within, "no ledger row", run])
    rows.append(["3", "non-rigid brain deformation", "0.7-7 um; the floor after ARFI", floor, _ledger(results, "E8-floor3-deformation"), run])
    # 4 recursion depth
    measured, run = UNSUPPORTED, "-"
    g = _reference_group(e3[1]) if e3 is not None else None
    if g is not None:
        ell, rho = _at_rho(g, 48.0, "mean_ell")
        measured = (f"{ell:.2f} octaves at {rho:g} dB, {max(g['mean_ell']):.2f} at best; {g['db_per_level']:.2f} dB/level "
                    f"(95 % {_ci(g['db_per_level_ci95'])}), gamma 0.5 assumed")
        run = f"`{e3[0]}`"
    rows.append(["4", "recursion discovery depth", "4-6 octaves", measured, _ledger(results, "C3-octave-rate"), run])
    lo, hi = (float(q.to("um").magnitude) for q in L_INDEP)
    rows.append(["5", "biological independence", "450-1500 um", f"input, not measured here: {lo:.0f}-{hi:.0f} um (constants.L_INDEP)",
                 "not an instrument claim", "-"])
    rows.append(["6", "acoustic k-space support", "abs(q) <= 2k; never reached", "not tested by this harness", "no ledger row", "-"])
    return _table("E.8 Which floor binds (E2, E3, E7)", ["floor", "what", "appendix", "measured", "ledger", "run"], rows)


TABLES = (table_c1_operating_points, table_c4_quotable_numbers, table_d2_resolution_and_floor, table_e8_binding_floors)


if __name__ == "__main__":
    print("\n\n".join(fn(Path("results")) for fn in TABLES))
