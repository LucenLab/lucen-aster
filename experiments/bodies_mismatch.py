"""Track ``mismatch``: E21 (what an operator error costs, by null) and E24 (hardware tolerances).

Both sweep ``experiments.mismatch_seed`` and judge no claim of the appendix. What they compare
with is fixed here, before any run:

E21, three first-order predictions (docs: the brief of the track; constants below):
  1. under the ``truth`` null (the ideal of a null learned from data) false features pass
     FALSE_START per seed where the level-0 nulled template residue eps_r, times the amplitude
     SNR rho0, lies in EPS_R_RHO0;
  2. the error size at which false features start is larger under ``truth`` than under ``model``
     by R_C KAPPA_C / kappa at 8 nm of clutter, within a factor RATIO_TOL, and by less than
     COINCIDE_MAX at 0.008 nm;
  3. the level-0 position bias is the noise-free shift of the fitted position under every null:
     in at least BIAS_CELLS of the cells where level 0 is found the mean of (error - shift) is
     within BIAS_Z standard errors of zero (0.95 expected). Reported beside it: the error at which
     the shift is one CRB, against ONE_CRB_ERROR at 48.3 dB.
``passed`` is "all three hold"; a prediction that fails or cannot be determined is a result.

E24, one hardware property wrong at a time: per property, calibration and null, the value that
costs one ladder level, that gives FALSE_TOL false features per seed (strictly and once
registered), that moves level 0 by one CRB, and that leaves eps_r = EPS_R_REF; a screen (or a
registration) "absorbs" a property when it raises the false-feature threshold ABSORB times or
takes it out of the range. :func:`tolerances_markdown` turns a run into docs/studies/tolerances.md.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import numpy as np

from asterism.units import amplitude_ratio_from_db

# -- E21: the predictions, fixed before the run ----------------------------------------------
FALSE_START = 0.5                  # false features per seed: "false features start"
EPS_R_RHO0 = (5.0, 12.5)           # prediction 1: eps_r rho0 where they start under the truth null
R_C = 2542.0                       # clutter over the level-0 source in the raw matrix at 8 nm (measured)
KAPPA_C, KAPPA = 0.9, (0.43, 0.64)
RATIO_TOL = 3.0                    # prediction 2: the measured ratio within this factor of R_C KAPPA_C / kappa
COINCIDE_MAX = 10.0                # prediction 2 at 0.008 nm: "the two nulls nearly coincide" = within this factor
BIAS_Z, BIAS_CELLS = 2.0, 0.90     # prediction 3
BIAS_MIN_FOUND = 0.5               # ... judged in cells where level 0 is found in at least this share of seeds
ONE_CRB_ERROR = 2.7e-3             # the error (eps_r) at which the shift is one CRB at 48.3 dB (first order)

# -- E24 ---------------------------------------------------------------------------------------
FALSE_TOL = 0.1                    # false features per seed
EPS_R_REF = 3.8e-2                 # the residue the first-order estimates were made for (48.3 dB, data-given null)
ABSORB = 3.0
LABELS = {"sound_speed": ("sound speed", "dc/c"), "frequency": ("centre frequency", "df/f"),
          "focal_depth": ("focal depth", "um"), "position_lateral": ("element position, lateral", "um rms"),
          "position_axial": ("element position, axial", "um rms"), "element_width": ("element width", "wavelengths"),
          "attenuation": ("unmodelled attenuation", "dB/cm"), "gain": ("element gain", "rms, relative"),
          "smooth": ("element gain varying with x", "rms, relative")}
PENDING = (
    ("timing jitter between blocks", "needs frames from the tissue track",
     "12 nm = 15.6 ps of two-way delay; 1 ps = 0.77 nm"),
    ("sound-speed drift between on and off blocks", "needs frames from the tissue track",
     "a drift of 3e-7 between on and off blocks equals 12 nm at 40 mm"),
)


# -- threshold arithmetic ------------------------------------------------------------------------

def _clean(x, y) -> tuple:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y) & (x > 0)
    order = np.argsort(x[keep])
    return x[keep][order], y[keep][order]


def crossing(x, y, level: float, rising: bool = True) -> dict:
    """The first x (increasing) at which y passes ``level`` -- upward, or downward with
    ``rising`` False -- interpolated linearly in y against log x. ``status`` is ``bracketed``,
    ``below the range`` (already past at the smallest x, whose value is returned as a bound) or
    ``above the range`` (never reached; the largest x is returned as a bound)."""
    x, y = _clean(x, y)
    if not x.size:
        return {"status": "no data", "value": float("nan")}
    s = 1.0 if rising else -1.0
    y, level = s * y, s * level
    if y[0] >= level:
        return {"status": "below the range", "value": float(x[0])}
    for i in range(1, x.size):
        if y[i] >= level:
            t = (level - y[i - 1]) / (y[i] - y[i - 1])
            return {"status": "bracketed", "value": float(np.exp(np.log(x[i - 1]) + t * (np.log(x[i]) - np.log(x[i - 1]))))}
    return {"status": "above the range", "value": float(x[-1])}


def interpolate(x, y, at: float) -> float:
    """y at x = ``at``, log-log (y positive), held beyond the ends."""
    x, y = _clean(x, y)
    keep = y > 0
    if not np.any(keep) or not np.isfinite(at) or at <= 0:
        return float("nan")
    return float(np.exp(np.interp(np.log(at), np.log(x[keep]), np.log(y[keep]))))


def _groups(cells: list, keys: tuple) -> dict:
    out: dict = {}
    for c in cells:
        out.setdefault(tuple(c[k] for k in keys), []).append(c)
    return {k: sorted(v, key=lambda c: c["size"]) for k, v in sorted(out.items(), key=lambda kv: str(kv[0]))}


def _col(group: list, key: str) -> list:
    return [c.get(key, float("nan")) for c in group]


def _rho0(rho_db: float) -> float:
    return float(amplitude_ratio_from_db(float(rho_db)))


# -- E21 -----------------------------------------------------------------------------------------

CURVE_KEYS = ("family", "null", "rho_agg_db", "clutter_nm")


def curves_e21(cells: list) -> list:
    """Per family, null, SNR and clutter level: every measured column against the error size,
    and where false features start (strictly, and once registered)."""
    out = []
    for key, g in _groups(cells, CURVE_KEYS).items():
        size = _col(g, "size")
        start = crossing(size, _col(g, "false_features_per_seed"), FALSE_START)
        one_crb = crossing(size, _col(g, "level0_abs_shift_over_crb"), 1.0)
        out.append({**dict(zip(CURVE_KEYS, key)), "size": size,
                    "depth": _col(g, "ell_realised_mean"), "depth_registered": _col(g, "ell_registered_mean"),
                    "false_per_seed": _col(g, "false_features_per_seed"),
                    "false_registered_per_seed": _col(g, "false_registered_per_seed"),
                    "level0_bias_over_crb": _col(g, "level0_bias_over_crb"),
                    "level0_abs_shift_over_crb": _col(g, "level0_abs_shift_over_crb"),
                    "eps_r": _col(g, "eps_r"), "model_residue": _col(g, "model_residue"),
                    "residue_peak_db": _col(g, "residue_peak_db"), "template_peak_db": _col(g, "template_peak_db"),
                    "clutter_leak_snr_db": _col(g, "clutter_leak_snr_db"),
                    "false_start": start,
                    "false_start_registered": crossing(size, _col(g, "false_registered_per_seed"), FALSE_START),
                    "eps_r_at_false_start": interpolate(size, _col(g, "eps_r"), start["value"]),
                    "model_residue_at_false_start": interpolate(size, _col(g, "model_residue"), start["value"]),
                    "one_crb": one_crb, "eps_r_at_one_crb": interpolate(size, _col(g, "eps_r"), one_crb["value"])})
    return out


def _overall(rows: list) -> str:
    if any(r["status"] == "fails" for r in rows):
        return "fails"
    return "holds" if rows and all(r["status"] == "holds" for r in rows) else "not determined"


def judge_e21(cells: list) -> dict:
    """The three predictions against the cells of a run (module docstring)."""
    curves = curves_e21(cells)
    by = {tuple(c[k] for k in CURVE_KEYS): c for c in curves}

    # 1. where false features start under the truth null, as eps_r rho0
    rows1 = []
    for c in curves:
        if c["null"] != "truth":
            continue
        ok = c["false_start"]["status"] == "bracketed"
        val = c["eps_r_at_false_start"] * _rho0(c["rho_agg_db"]) if ok else float("nan")
        rows1.append({"family": c["family"], "rho_agg_db": c["rho_agg_db"], "clutter_nm": c["clutter_nm"],
                      "size": c["false_start"]["value"], "bracket": c["false_start"]["status"],
                      "eps_r": c["eps_r_at_false_start"] if ok else float("nan"), "eps_r_times_rho0": val,
                      "predicted": list(EPS_R_RHO0),
                      "status": ("holds" if EPS_R_RHO0[0] <= val <= EPS_R_RHO0[1] else "fails") if ok else "not determined"})

    # 2. truth over model, at each clutter level
    lo, hi = R_C * KAPPA_C / max(KAPPA), R_C * KAPPA_C / min(KAPPA)
    rows2 = []
    for (family, null, rho, clutter), c in by.items():
        m = by.get((family, "model", rho, clutter))
        if null != "truth" or m is None:
            continue
        ok = c["false_start"]["status"] == m["false_start"]["status"] == "bracketed"
        ratio = c["false_start"]["value"] / m["false_start"]["value"]
        scale = float(clutter) / 8.0
        if scale * R_C > 100.0:                      # the as-written clutter: thousands of times the source
            predicted = [lo * scale, hi * scale]
            holds = predicted[0] / RATIO_TOL <= ratio <= predicted[1] * RATIO_TOL
        else:                                        # the tissue reading's: the nulls nearly coincide
            predicted = [1.0, COINCIDE_MAX]
            holds = 1.0 / COINCIDE_MAX <= ratio <= COINCIDE_MAX
        rows2.append({"family": family, "rho_agg_db": rho, "clutter_nm": clutter, "ratio": ratio if ok else float("nan"),
                      "bound": None if ok else f"truth {c['false_start']['status']}, model {m['false_start']['status']}: "
                                              f"{c['false_start']['value']:.3g} / {m['false_start']['value']:.3g}",
                      "truth_size": c["false_start"]["value"], "model_size": m["false_start"]["value"],
                      "predicted": predicted, "status": ("holds" if holds else "fails") if ok else "not determined"})

    # 3. bias = noise-free shift, cell by cell. Judged against the shift of the template alone; the
    #    same count with the leaked clutter in the noise-free fit is kept beside it, unjudged.
    judged, outside, by_null, with_clutter = 0, [], {}, {}
    for c in cells:
        se, d = c.get("bias_minus_shift_se_um"), c.get("bias_minus_shift_um")
        if c.get("level0_found", 0.0) < BIAS_MIN_FOUND or se is None or not np.isfinite(se) or se <= 0:
            continue
        judged += 1
        z = float(d / se)
        tally = by_null.setdefault(c["null"], [0, 0])
        tally[0] += 1
        if abs(z) > BIAS_Z:
            tally[1] += 1
            outside.append({k: c.get(k) for k in ("family", "null", "rho_agg_db", "clutter_nm", "size")} | {"z": z})
        se_c, d_c = c.get("bias_minus_shift_with_clutter_se_um"), c.get("bias_minus_shift_with_clutter_um")
        if se_c is not None and np.isfinite(se_c) and se_c > 0:
            t = with_clutter.setdefault(c["null"], [0, 0])
            t[0] += 1
            t[1] += int(abs(d_c / se_c) > BIAS_Z)
    within = 1.0 - len(outside) / judged if judged else float("nan")
    one_crb = [{"family": c["family"], "null": c["null"], "rho_agg_db": c["rho_agg_db"], "clutter_nm": c["clutter_nm"],
                "size": c["one_crb"]["value"], "bracket": c["one_crb"]["status"], "eps_r": c["eps_r_at_one_crb"],
                "over_predicted": c["eps_r_at_one_crb"] / ONE_CRB_ERROR * _rho0(c["rho_agg_db"]) / _rho0(48.3)}
               for c in curves if c["one_crb"]["status"] == "bracketed"]
    return {
        "false_features_start_under_truth": {"status": _overall(rows1), "rows": rows1},
        "truth_over_model": {"status": _overall(rows2), "rows": rows2},
        "bias_is_the_noise_free_shift": {
            "status": "not determined" if not judged else ("holds" if within >= BIAS_CELLS else "fails"),
            "cells_judged": judged, "share_within": within, "required": BIAS_CELLS,
            "by_null": {k: {"judged": v[0], "outside": v[1]} for k, v in by_null.items()},
            "by_null_with_the_clutter_in_the_shift": {k: {"judged": v[0], "outside": v[1]} for k, v in with_clutter.items()},
            "outside": outside, "one_crb": one_crb, "one_crb_predicted_eps_r_at_48p3_db": ONE_CRB_ERROR},
    }


def _sweep(cfg: dict, outdir) -> tuple:
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.mismatch_seed")
    cells = [{"axes": c["cell"], "hash": c["hash"], **c["summary"]} for c in sweep["cells"]]
    return cells, {k: v for k, v in sweep.items() if k != "cells"}


def e21_mismatch_cost(cfg, outdir: Path, rng) -> dict:
    """What an operator error costs, by null (module docstring). Judges no claim."""
    cells, sweep = _sweep(cfg, outdir)
    predictions = judge_e21(cells)
    return {"passed": all(p["status"] == "holds" for p in predictions.values()), "predictions": predictions,
            "curves": curves_e21(cells), "cells": cells, "claims": {}, "supports": [], "refutes": [],
            "violation_allowed": False, "sweep": sweep}


# -- E24 -----------------------------------------------------------------------------------------

ROW_KEYS = ("family", "calibrate", "null", "rho_agg_db")


def rows_e24(cells: list, estimates: dict) -> list:
    """One row per property, calibration, null and SNR: the four thresholds, with their brackets."""
    best: dict = {}
    for c in cells:                                    # the depth an unharmed ladder reaches under this null and SNR
        k = (c["null"], c["rho_agg_db"])
        best[k] = max(best.get(k, 0.0), c["ell_realised_mean"])
    rows = []
    for key, g in _groups(cells, ROW_KEYS).items():
        family, calibrate, null, rho = key
        size = _col(g, "size")
        rows.append({"property": family, "calibrate": calibrate, "null": null, "rho_agg_db": rho,
                     "estimate": estimates.get(family), "sizes": size, "depth_unharmed": best[(null, rho)],
                     "depth": _col(g, "ell_realised_mean"), "false_per_seed": _col(g, "false_features_per_seed"),
                     "false_registered_per_seed": _col(g, "false_registered_per_seed"), "eps_r": _col(g, "eps_r"),
                     "one_level": crossing(size, _col(g, "ell_realised_mean"), best[(null, rho)] - 1.0, rising=False),
                     "false_0p1": crossing(size, _col(g, "false_features_per_seed"), FALSE_TOL),
                     "false_0p1_registered": crossing(size, _col(g, "false_registered_per_seed"), FALSE_TOL),
                     "one_crb": crossing(size, _col(g, "level0_abs_shift_over_crb"), 1.0),
                     "eps_r_3p8e-2": crossing(size, _col(g, "eps_r"), EPS_R_REF)})
    return rows


def absorbs(before: dict, after: dict) -> str:
    """Does a remedy move a threshold? ``before`` / ``after`` are crossings of the same quantity
    without and with it: yes when the threshold rises ABSORB times or leaves the range upward."""
    b, a = before["status"], after["status"]
    if b == "above the range" and a == "above the range":
        return "not needed in this range"
    if a == "above the range":
        return "yes"
    if b == "below the range" and a == "below the range":
        return "no (both below the range)"
    if b == "below the range":
        return f"yes (x{after['value'] / before['value']:.1f} or more)" if after["value"] >= ABSORB * before["value"] else "no"
    if a == "below the range" or b == "above the range":
        return "no (worse)"
    ratio = after["value"] / before["value"]
    return f"yes (x{ratio:.1f})" if ratio >= ABSORB else f"no (x{ratio:.2f})"


def estimates_e24(cfg: dict) -> dict:
    """The first-order estimate per property: ``e24.estimates``, or the centres of the ladders
    of values (``mismatch.centre``), which are those estimates."""
    given = (cfg.get("e24", {}) or {}).get("estimates")
    if given:
        return dict(given)
    centre = (cfg.get("mismatch", {}) or {}).get("centre") or {}
    return {k: v for k, v in centre.items() if not isinstance(v, dict)} if isinstance(centre, dict) else {}


def e24_tolerances(cfg, outdir: Path, rng) -> dict:
    """Hardware tolerances (module docstring). Judges no claim; writes tolerances.md beside the metrics."""
    cells, sweep = _sweep(cfg, outdir)
    e24 = cfg.get("e24", {}) or {}
    rows = rows_e24(cells, estimates_e24(cfg))
    channel = channel_rows(cfg) if e24.get("channel") else []
    metrics = {"passed": bool(rows) and all(np.isfinite(c["ell_realised_mean"]) for c in cells), "rows": rows,
               "channel_rows": channel, "cells": cells, "claims": {}, "supports": [], "refutes": [],
               "violation_allowed": False, "sweep": sweep, "name": cfg.get("name"),
               "n_seeds": int(cfg["run"].get("seeds", 0)), "clutter_nm": float(cfg["clutter"]["amplitude_nm"])}
    (Path(outdir) / "tolerances.md").write_text(tolerances_markdown(metrics), encoding="utf-8")
    return metrics


def channel_rows(cfg: dict) -> list:
    """The rows that need a finite band (a per-element delay, the pulse bandwidth, the range
    gate): through synth.fmc and the front end. See experiments/mismatch_channel.py."""
    from experiments.mismatch_channel import channel_rows as rows

    return rows(cfg)


def _fmt(c: dict | None) -> str:
    if c is None or c["status"] == "no data":
        return "n/a"
    v = f"{c['value']:.3g}"
    return {"bracketed": v, "below the range": f"< {v}", "above the range": f"> {v}"}[c["status"]]


def _fmt_reach(c: dict) -> str:
    """A threshold of mismatch_channel.reach: a value, or the end of the range it lies beyond."""
    v = f"{c['value']:.3g}"
    return {"bracketed": v, "already at the mildest": f"reached already at {v}", "not reached": f"not reached at {v}"}[c["status"]]


def _ratio(c: dict | None, estimate) -> str:
    if c is None or not estimate or c["status"] == "no data":
        return "n/a"
    r = f"{c['value'] / float(estimate):.2f}"
    return {"bracketed": r, "below the range": f"< {r}", "above the range": f"> {r}"}[c["status"]]


def tolerances_markdown(metrics: dict) -> str:
    """docs/studies/tolerances.md from the metrics of an E24 run."""
    rows = metrics["rows"]
    idx = {(r["property"], r["calibrate"], r["null"], float(r["rho_agg_db"])): r for r in rows}
    seen = {r["property"] for r in rows}
    props = [p for p in LABELS if p in seen] + sorted(seen - set(LABELS))
    rhos = sorted({float(r["rho_agg_db"]) for r in rows})
    nulls = [n for n in ("truth", "model") if any(r["null"] == n for r in rows)]
    out = ["# Hardware tolerances", "",
           f"Generated by `experiments/bodies_mismatch.py::tolerances_markdown` from run `{metrics.get('hash', 'unhashed')}` "
           f"of `{metrics.get('name', 'E24_tolerances')}` ({metrics.get('n_seeds', '?')} seeds per cell; clutter "
           f"{metrics.get('clutter_nm', '?')} nm rms). Simulated; one property wrong at a time, everything else exact.", "",
           "Each property was run at seven values log-spaced over a factor 100 about its first-order estimate "
           f"(the value expected to leave a nulled template residue of {EPS_R_REF:g} at 48.3 dB under a data-given null), "
           "uncalibrated and after ONE per-element screen fitted to a noise-free pilot on axis. A threshold outside "
           "the range is given as a bound (`<` the smallest value run, `>` the largest).", "",
           "Columns: the value that costs one ladder level (mean depth one below the unharmed ladder's); the value at "
           f"which {FALSE_TOL:g} false features per seed appear, scored strictly at w/10; the same after the rigid "
           "offset between the truth and the peeled list is registered out; the value that moves the level-0 feature "
           "by one CRB (noise-free shift); and the value that leaves "
           f"eps_r = {EPS_R_REF:g}, over the first-order estimate. A screen or a registration \"absorbs\" a property "
           f"when it raises the false-feature threshold {ABSORB:g} times or takes it out of the range.", ""]
    for null in nulls:
        for rho in rhos:
            title = "a data-given null (`truth`)" if null == "truth" else "the modelled null (`model`)"
            out += [f"## {title}, {rho:g} dB", "",
                    "| property | unit | estimate | screen | one level | 0.1 false | 0.1 false, registered | one CRB | "
                    "eps_r 3.8e-2 over estimate | one screen absorbs it | a registration absorbs it |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for p in props:
                label, unit = LABELS.get(p, (p, ""))
                bare, cal = idx.get((p, "none", null, rho)), idx.get((p, "pilot", null, rho))
                for name, r in (("none", bare), ("one, on axis", cal)):
                    if r is None:
                        continue
                    screen = absorbs(bare["false_0p1"], cal["false_0p1"]) if bare and cal and r is cal else ""
                    out.append(f"| {label} | {unit} | {format(r['estimate'], 'g') if r['estimate'] is not None else 'n/a'} | {name} | "
                               f"{_fmt(r['one_level'])} | {_fmt(r['false_0p1'])} | {_fmt(r['false_0p1_registered'])} | "
                               f"{_fmt(r['one_crb'])} | {_ratio(r['eps_r_3p8e-2'], r['estimate'])} | {screen} | "
                               f"{absorbs(r['false_0p1'], r['false_0p1_registered'])} |")
            out.append("")
    if metrics.get("channel_rows"):
        out += ["## Properties that need a finite band (time-domain path)", "",
                "Through `synth.fmc` and the front end (`experiments/mismatch_channel.py`), on ONE point target at a "
                "time: the residue eps_r its matrix leaves against the single-frequency template, position and "
                "amplitude refitted, on axis and 10 mm off it, and off axis after one screen fitted on axis. No ladder "
                f"was peeled for these rows; the threshold is the value at which eps_r first reaches {EPS_R_REF:g}. "
                "Values run from the mildest to the most severe; a negative gate margin means the flat part of the "
                "gate starts inside the ROI's echoes.", "",
                "| property | unit | values | eps_r on axis | eps_r off axis | eps_r off axis, one screen | "
                "threshold on axis | threshold off axis | one screen |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in metrics["channel_rows"]:
            cols = [", ".join(f"{v:.2g}" for v in r[k]) for k in ("eps_r", "eps_r_off_axis", "eps_r_after_screen")]
            out.append(f"| {r['property']} | {r['unit']} | {', '.join(f'{v:.3g}' for v in r['values'])} | {cols[0]} | "
                       f"{cols[1]} | {cols[2]} | {_fmt_reach(r['threshold'])} | {_fmt_reach(r['threshold_off_axis'])} | "
                       f"{r['after_screen']} |")
        out.append("")
    out += ["## How to read the false features", "",
            "A wrong sound speed, centre frequency or focal depth scales the estimator's lateral axis: a feature off "
            "axis is displaced in proportion to its offset. The strict score counts a true feature displaced by more "
            "than w/10 as false, and the registration used here removes a rigid offset, not a scale. Where the "
            "false-feature and one-level columns do not move with the screen although eps_r does, that displacement, "
            "not the template residue, is what the columns show.", "",
            "## Pending: not simulated", "",
            "| property | why | conversion |", "| --- | --- | --- |"]
    out += [f"| {name} | {why} | {conv} |" for name, why, conv in PENDING]
    if not metrics.get("channel_rows"):
        out.append("| per-element delay, pulse bandwidth, range gate | need the time-domain path (`synth.fmc`, the front "
                   "end): not run here | a delay is a phase 2 pi f0 tau at the carrier and differs across the band |")
    prose = [line if line.startswith(("|", "#")) else textwrap.fill(line, 100) for line in out]     # tables stay on one line
    return "\n".join(prose) + "\n"


BODIES = {"E21": e21_mismatch_cost, "E24": e24_tolerances}


if __name__ == "__main__":
    # python experiments/bodies_mismatch.py <E24 metrics.json> <out.md> [<config.yaml>]
    # The table of a finished run. With a config, the time-domain rows are computed from its
    # e24.channel block when the run skipped them (a development run with e24.channel: null).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    m = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if len(sys.argv) > 3 and not m.get("channel_rows"):
        from experiments.mismatch_channel import channel_rows as _rows
        from experiments.registry import resolve_config

        m["channel_rows"] = _rows(resolve_config(sys.argv[3]))
    Path(sys.argv[2]).write_text(tolerances_markdown(m), encoding="utf-8")
