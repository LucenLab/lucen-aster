"""E31: a real point target against the matrix the harness assumes; the loader's acceptance gate.

For one recording of wire targets in a phantom (one transmit per element):

  targets  the point-like maxima of a coarse image, in the middle of the recorded depths; the
           brightest is THE target, the next few serve the time-zero question;
  time     ``point_fit.fit_point`` on each wire with the sound speed held. One wire cannot tell
           a time-zero offset from a sound speed: its depth comes from the wavefront's curvature
           (which fixes depth x speed), its arrival from depth / speed, so a speed wrong by 1 %
           reads as an offset of 2 % of the two-way time -- 1.3 us at 70 mm. Wires at several
           depths can: the offset each one returns is then a line in its two-way time,
           t_off_i = t_true + T_i (c^2 / c_true^2 - 1). The slope gives the speed, the fits are
           repeated at that speed, and what is left is one offset with its scatter over wires.
  delay    the residual phase at f0 per element of THE target, as a delay, against lambda / 20;
  rank     the second singular value of the matrix gated about it, against the first singular
           value of gates the same length at the same depth with no target in them;
  width    its two-way width through the model's own point responses, against
           ``forward.psf.measure_psf`` for the recorded aperture.

and beside the three marks the same numbers for one scatterer put at the fitted position
through ``asterism.synth`` for the recorded array: what the simulation predicts.

The marks were fixed in docs/studies/public_recordings.md before a value of any file was read. What
was changed after the first look at the data is marked there: the image and the fits start
from the sound speed the deposit gives for the phantom, not the scanner's; the delays are
read from sums over the aperture, not pair by pair; the speed comes from several wires.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter

from asterism.forward.psf import _fwhm, measure_psf
from asterism.forward.steering import steering_matrix
from asterism.io.recording import RawRecording
from asterism.units import Q_

from .point_fit import fit_point
from .real_data import coarse_image
from .real_measures import synthetic_point


def depth_range_mm(rec: RawRecording) -> tuple:
    """(first, last) depth the record covers on the scanner's sound speed, mm."""
    c = float(rec.c.to("mm/us").magnitude)
    t0 = float(np.min(rec.t0.to("us").magnitude))
    return max(0.5 * c * t0, 0.0), 0.5 * c * (t0 + rec.n_samples / float(rec.fs.to("MHz").magnitude))


def start_speed(rec: RawRecording, pt: dict):
    """The sound speed the image is formed and the fits are started with: ``c_start_m_s`` (what
    the deposit says of the medium) when the config gives one, else the scanner's."""
    return rec.c if pt.get("c_start_m_s") is None else Q_(float(pt["c_start_m_s"]), "m/s")


def _run(profile: np.ndarray, i: int) -> int:
    """Length of the run of samples at or above half of ``profile[i]`` that holds i."""
    half = 0.5 * profile[i]
    lo = i
    while lo > 0 and profile[lo - 1] >= half:
        lo -= 1
    hi = i
    while hi < profile.size - 1 and profile[hi + 1] >= half:
        hi += 1
    return hi - lo + 1


def find_targets(rec: RawRecording, pt: dict) -> dict:
    """Point-like local maxima of a coarse image over the array's lateral extent and the given
    fraction of the recorded depths, brightest first: a maximum counts if its -6 dB footprint
    is under ``footprint_mm`` either way, it is within ``level_db`` of the brightest one that
    counts, and it is ``separation_mm`` from every one already taken; at most ``n_targets``."""
    pixel = float(pt["pixel_mm"])
    x = rec.aperture.positions.to("mm").magnitude[:, 0]
    z_first, z_last = depth_range_mm(rec)
    f_lo, f_hi = (float(v) for v in pt["depth_fraction"])
    xs = np.arange(x.min(), x.max() + pixel / 2, pixel)
    zs = np.arange(z_first + f_lo * (z_last - z_first), z_first + f_hi * (z_last - z_first) + pixel / 2, pixel)
    image = coarse_image(rec, Q_(xs, "mm"), Q_(zs, "mm"), n_transmits=int(pt["n_transmits"]), c=start_speed(rec, pt))
    peaks = np.argwhere((image == maximum_filter(image, size=9)) & (image > 0))
    order = np.argsort(-image[peaks[:, 0], peaks[:, 1]])
    taken, passed_over, cut_off = [], [], []
    pos = rec.aperture.positions.to("mm").magnitude
    c_mm_us = float(start_speed(rec, pt).to("mm/us").magnitude)
    first = float(np.max(rec.t0.to("us").magnitude))
    last = float(np.min(rec.t0.to("us").magnitude)) + rec.n_samples / float(rec.fs.to("MHz").magnitude)
    margin = 4.0 * float(pt["gate_periods"]) / float(rec.f0.to("MHz").magnitude)      # the first pass's gate
    for k in order[:400]:
        i, j = (int(v) for v in peaks[k])
        foot = [float(_run(image[i, :], j) * pixel), float(_run(image[:, j], i) * pixel)]
        level = float(20 * np.log10(image[i, j] / image.max()))
        here = {"x_mm": float(xs[j]), "z_mm": float(zs[i]), "footprint_mm": foot, "level_db": level}
        if max(foot) > float(pt["footprint_mm"]):
            if not taken:
                passed_over.append(here)
            continue
        reach = np.linalg.norm(pos - np.array([here["x_mm"], 0.0, here["z_mm"]])[None, :], axis=1) / c_mm_us
        if 2.0 * reach.max() + margin > last or 2.0 * reach.min() - margin < first:
            cut_off.append(here)                   # the record does not hold its echo for every pair
            continue
        if taken and level < taken[0]["level_db"] - float(pt["level_db"]):
            break
        if all(np.hypot(here["x_mm"] - t["x_mm"], here["z_mm"] - t["z_mm"]) >= float(pt["separation_mm"]) for t in taken):
            taken.append(here)
        if len(taken) >= int(pt["n_targets"]):
            break
    if not taken:
        raise ValueError(f"no point-like maximum in the image (footprint limit {pt['footprint_mm']} mm): {passed_over[:5]}")
    return {"targets": taken, "passed_over": passed_over, "cut_off_by_the_record": cut_off,
            "image_mm": {"x": [float(xs[0]), float(xs[-1])], "z": [float(zs[0]), float(zs[-1])], "pixel": pixel},
            "image_median_db": float(20 * np.log10(np.median(image) / image.max()))}


def reconcile(rec: RawRecording, targets: list, pt: dict) -> dict:
    """One sound speed and one time-zero offset for all the wires (see the module docstring).
    Returns the speed, the offset (mean over wires at that speed) with its scatter, the rounds
    and the final fit of every wire, the first being THE target's.

    The speed is left as started, and ``speed_note`` says why, when the wires cannot give one:
    fewer than three of them; two-way times spanning under a fifth of their mean (the slope over
    so short a span is too uncertain to be a speed); or a step after which some wire keeps under
    0.7 of its coherence (a speed at which a wire goes out of focus is not the medium's: the
    step is undone). A step is at most 2 % of the speed. The last two guards were added after
    the L12-5 recording, whose wires span 26-33 us, was followed to 1415 and then 1544 m/s while
    every wire's coherence fell tenfold; tests/test_recording.py holds all three."""
    kw = {"periods": float(pt["gate_periods"]), "taper": float(pt["taper"])}
    c = float(start_speed(rec, pt).to("m/s").magnitude)
    starts = [np.array([1e3 * t["x_mm"], 0.0, 1e3 * t["z_mm"]]) for t in targets]
    apex = rec.aperture.positions.to("um").magnitude
    rounds, fits, kept, note = [], [], None, None
    for it in range(int(pt["speed_rounds"]) + 1):
        fits = [fit_point(rec, Q_(s, "um"), c=Q_(c, "m/s"), **kw) for s in starts]
        if kept is not None and any(not f["coherence"] >= 0.7 * g["coherence"] for f, g in zip(fits, kept[1])):
            # a speed at which a wire goes out of focus is not the medium's: the step is undone
            note = f"the step to {c:.1f} m/s put a wire out of focus; the speed stays at {kept[0]:.1f} m/s"
            c, fits = kept
            break
        two_way = np.array([2.0 * np.min(np.linalg.norm(np.asarray(f["position_um"])[None, :] - apex, axis=1)) / c
                            for f in fits])                    # us: um over um / us, which is what m / s is
        offs = np.array([f["t_off_us"] for f in fits])
        slope, intercept = (np.polyfit(two_way, offs, 1) if len(fits) >= 3 else (0.0, float(np.mean(offs))))
        rounds.append({"c_m_s": c, "t_off_us": [float(v) for v in offs], "two_way_us": [float(v) for v in two_way],
                       "slope": float(slope), "intercept_us": float(intercept),
                       "coherence": [float(f["coherence"]) for f in fits]})
        if it == int(pt["speed_rounds"]):
            break
        if len(fits) < 3:
            note = "fewer than three wires: no slope to read a speed from, which stays as started"
            break
        if np.ptp(two_way) < 0.2 * np.mean(two_way):
            note = "the wires span under a fifth of their two-way time: the slope is not a speed, which stays as started"
            break
        kept = (c, fits)
        if len(rounds) == 1:                       # the paraxial reading of the slope ...
            c_next = c / np.sqrt(max(1.0 + float(slope), 0.25))
        else:                                      # ... then the secant through the last two rounds
            s_old, c_old = rounds[-2]["slope"], rounds[-2]["c_m_s"]
            c_next = c - float(slope) * (c - c_old) / (float(slope) - s_old) if float(slope) != s_old else c
        c = float(np.clip(c_next, 0.98 * c, 1.02 * c))
        # the curvature fixes depth x speed: at the new speed the wires sit at the old depth x old / new
        starts = [np.asarray(f["position_um"]) * np.array([1.0, 1.0, rounds[-1]["c_m_s"] / c]) for f in fits]
    offs = np.array([f["t_off_us"] for f in fits])
    return {"c_m_s": c, "t_off_us": float(np.mean(offs)), "t_off_sd_us": float(np.std(offs, ddof=1)) if offs.size > 1 else None,
            "t_off_extrapolated_us": rounds[-1]["intercept_us"], "n_wires": len(fits), "rounds": rounds, "fits": fits,
            "speed_note": note}


def model_width_um(rec: RawRecording, point_um: np.ndarray, lam_um: float) -> tuple:
    """(w_2way of ``measure_psf`` for the recorded aperture at ``point_um``, na used for its grid)."""
    ap = rec.aperture
    pos = ap.positions.to("um").magnitude
    reach = np.linalg.norm(pos - point_um[None, :], axis=1)
    half_extent = 0.5 * float(np.ptp(pos[:, 0]))
    na = float(half_extent / np.hypot(half_extent, reach.min()))
    w_par = 0.51 * lam_um / (2.0 * na)
    grid = Q_(np.linspace(-12.0 * w_par, 12.0 * w_par, 4801), "um")
    rep = measure_psf(ap, ap, Q_(point_um, "um"), Q_(lam_um, "um"), grid, na)
    return float(rep.w_2way.to("um").magnitude), na


def measured_width_um(rec: RawRecording, Y: np.ndarray, point_um: np.ndarray, lam_um: float, w_model_um: float) -> float:
    """Full width at half maximum of p(x) = |<E(r0 + x e_x), Y>|, E the model's point response."""
    xs = np.arange(-6.0 * w_model_um, 6.0 * w_model_um + 1e-9, w_model_um / 200.0)
    pts = np.tile(point_um, (xs.size, 1))
    pts[:, 0] += xs
    A = steering_matrix(rec.aperture, Q_(pts, "um"), Q_(lam_um, "um"))
    prof = np.abs(np.einsum("mx,mq,qx->x", A.conj(), Y, A.conj(), optimize=True))
    try:
        return float(_fwhm(xs, prof / prof.max()))
    except ValueError:
        return float("nan")


def _about(rec: RawRecording, point_um, fit: dict, pt: dict, frame: int = 0) -> np.ndarray:
    f0 = float(rec.f0.to("MHz").magnitude)
    return rec.to_matrix(frame, about=Q_(np.asarray(point_um, dtype=float), "um"),
                         length=Q_(float(pt["gate_periods"]) / f0, "us"), taper=float(pt["taper"]),
                         c=Q_(fit["c_m_s"], "m/s"), t_off=Q_(fit["t_off_us"], "us"), overlap="first")


def measures(rec: RawRecording, fit: dict, pt: dict) -> dict:
    """The three numbers the marks are on, for a recording and the fit of its target."""
    f0 = float(rec.f0.to("MHz").magnitude)
    p = np.asarray(fit["position_um"], dtype=float)
    lam_um = fit["c_m_s"] / f0                                 # c [m/s] / f [MHz] is um
    Y = _about(rec, p, fit, pt)
    s = np.linalg.svd(Y, compute_uv=False)
    off = []
    for dx in pt["off_target_mm"]:
        q = p.copy()
        q[0] += 1e3 * float(dx)
        off.append(float(np.linalg.svd(_about(rec, q, fit, pt), compute_uv=False)[0] / s[0]))
    w_model, na = model_width_um(rec, p, lam_um)
    w_meas = measured_width_um(rec, Y, p, lam_um, w_model)
    u, sv, vh = np.linalg.svd(Y)
    w_lead = measured_width_um(rec, sv[0] * np.outer(u[:, 0], vh[0]), p, lam_um, w_model)      # the target without its speckle
    floor = speckle_floor_periods(rec, Y, p, [_about(rec, p + np.array([1e3 * float(dx), 0.0, 0.0]), fit, pt)
                                              for dx in pt["off_target_mm"]],
                                  [p + np.array([1e3 * float(dx), 0.0, 0.0]) for dx in pt["off_target_mm"]], lam_um)
    return {"s2_over_s1": float(s[1] / s[0]), "s3_over_s1": float(s[2] / s[0]), "off_s1_over_s1": off,
            "energy_in_s1": float(s[0] ** 2 / np.sum(s**2)), "element_rms_speckle_floor_periods": floor,
            "element_rms_strong_periods": fit["element_rms_strong_us"] * f0,
            "element_rms_weighted_periods": fit["element_rms_weighted_us"] * f0,
            "off_s1_over_s1_median": float(np.median(off)), "s2_over_off_s1": float(s[1] / s[0] / np.median(off)),
            "w_measured_um": w_meas, "w_model_um": w_model, "w_ratio": w_meas / w_model, "na": na, "lambda_um": lam_um,
            "w_ratio_of_leading_term": w_lead / w_model,
            "element_rms_periods": fit["element_rms_us"] * f0, "element_max_periods": fit["element_max_us"] * f0,
            "element_group_rms_periods": fit["element_group_rms_us"] * f0,
            "pair_phase_rms_rad": fit["pair_phase_rms_rad"], "coherence": fit["coherence"],
            "t_off_periods": fit["t_off_us"] * f0}


def _side_sums(rec: RawRecording, Y: np.ndarray, point_um: np.ndarray, lam_um: float) -> list:
    """[transmit profile, receive profile]: Y with the model's phase to ``point_um`` taken out,
    summed over the other side."""
    d = np.linalg.norm(point_um[None, :] - rec.aperture.positions.to("um").magnitude, axis=1)
    comp = Y * np.exp(2j * np.pi * (d[:, None] + d[None, :]) / lam_um)
    return [comp.sum(axis=1), comp.sum(axis=0)]


def speckle_floor_periods(rec: RawRecording, Y: np.ndarray, point_um: np.ndarray, off: list, off_points: list,
                          lam_um: float, floor: float = 0.1) -> float:
    """What the delay mark's statistic would read if the delay model were exact: the RMS phase
    (as a fraction of a period) that the speckle of an off-target gate puts on each element's
    summed echo, over the elements the statistic keeps. Half of the speckle's power is in
    quadrature with the echo; the four off-target gates are averaged in power."""
    on = _side_sums(rec, Y, point_um, lam_um)
    noise = [np.mean([np.abs(side) ** 2 for side in sides], axis=0)
             for sides in zip(*[_side_sums(rec, Yo, po, lam_um) for Yo, po in zip(off, off_points)])]
    var = []
    for b, n2 in zip(on, noise):
        kept = np.abs(b) >= floor * np.abs(b).max()
        var.append(0.5 * n2[kept] / np.abs(b[kept]) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(var))) / (2.0 * np.pi))


def _slim(fit: dict) -> dict:
    return {k: v for k, v in fit.items() if not k.endswith("_profile_us")}


def analyse(rec: RawRecording, pt: dict) -> dict:
    """Everything E31 reports for one recording."""
    marks = pt["marks"]
    f0 = float(rec.f0.to("MHz").magnitude)
    found = find_targets(rec, pt)
    rec_all = reconcile(rec, found["targets"], pt)
    fit = rec_all["fits"][0]                                   # THE target: the brightest
    real = measures(rec, fit, pt)
    # the simulation's prediction: one scatterer at the fitted position, the same array, the same code
    c_fit = Q_(fit["c_m_s"], "m/s")
    sim_rec = synthetic_point(rec, Q_(fit["position_um"], "um"), c_fit)
    nudge = np.asarray(fit["position_um"]) + np.array([150.0, 0.0, 150.0])
    sim_fit = fit_point(sim_rec, Q_(nudge, "um"), c=c_fit, periods=float(pt["gate_periods"]), taper=float(pt["taper"]))
    sim = measures(sim_rec, sim_fit, pt)
    verdict = {
        "delay": {"measured": real["element_rms_periods"], "mark": float(marks["delay_periods"]),
                  "passed": bool(real["element_rms_periods"] <= float(marks["delay_periods"]))},
        "rank_one": {"measured": real["s2_over_off_s1"], "mark": float(marks["rank_one_factor"]),
                     "passed": bool(real["s2_over_off_s1"] <= float(marks["rank_one_factor"]))},
        "width": {"measured": real["w_ratio"] - 1.0, "mark": float(marks["width_rel"]),
                  "passed": bool(abs(real["w_ratio"] - 1.0) <= float(marks["width_rel"]))},
    }
    time_zero = {k: v for k, v in rec_all.items() if k != "fits"}
    time_zero.update({"t_off_periods": rec_all["t_off_us"] * f0,
                      "t_off_sd_periods": None if rec_all["t_off_sd_us"] is None else rec_all["t_off_sd_us"] * f0,
                      "per_period_of_speed_percent": 0.02 * rec_all["rounds"][-1]["two_way_us"][0] * f0,
                      "wires": [{"position_um": f["position_um"], "t_off_us": f["t_off_us"], "coherence": f["coherence"],
                                 "element_rms_periods": f["element_rms_us"] * f0} for f in rec_all["fits"]]})
    return {"probe": rec.meta.get("probe"), "file": rec.meta.get("file"), "f0_mhz": f0,
            "fs_mhz": float(rec.fs.to("MHz").magnitude), "c_scanner_m_s": float(rec.c.to("m/s").magnitude),
            "c_start_m_s": float(start_speed(rec, pt).to("m/s").magnitude),
            "n_elements": rec.n_elements, "n_frames": int(rec.n_frames), "image": found,
            "fit": _slim(fit), "time_zero": time_zero,
            "profiles_us": {"tx": fit["tx_profile_us"], "rx": fit["rx_profile_us"]},
            "real": real, "simulated": {**sim, "position_error_um": float(np.linalg.norm(
                np.asarray(sim_fit["position_um"]) - np.asarray(fit["position_um"])))},
            "marks": verdict, "passed": bool(all(v["passed"] for v in verdict.values()))}
