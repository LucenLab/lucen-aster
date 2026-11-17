"""E35: how fast one per-element screen fails across the field. Descriptive; no mark.

The harness corrects a skull with ONE complex gain per element for the whole ROI, and E13's
wave simulation says such a screen holds over 0.2-0.8 mm. A phantom under a meat layer has
wires a centimetre apart, which cannot resolve that; it can say whether the screen measured
on one wire is the screen of the next.

For every wire found in a recording, ``point_fit.fit_point`` gives the residual phase at f0 of
each element's summed echo, after the wire's own position and time zero are taken out: the
phase screen that wire sees (transmit and receive profiles). For every pair of wires the RMS
difference of their screens over the elements both see well is set against their separation.
If one screen served the field, that difference would be the noise of the two screens. The
same is done on the same phantom with nothing above it, where the screen should be nothing:
that is the floor of the measurement (speckle, and whatever the point-element model misses).
"""

from __future__ import annotations

import numpy as np

from asterism.io.recording import RawRecording
from asterism.units import Q_

from .point_fit import fit_point
from .point_target import find_targets, start_speed


def screens(rec: RawRecording, sf: dict) -> dict:
    """The wires of a recording and the phase screen each one sees (rad per element, transmit
    profile then receive profile; NaN where the element's summed echo is under ``floor``)."""
    found = find_targets(rec, sf)
    f0 = float(rec.f0.to("MHz").magnitude)
    wires = []
    for t in found["targets"]:
        fit = fit_point(rec, Q_([1e3 * t["x_mm"], 0.0, 1e3 * t["z_mm"]], "um"), c=start_speed(rec, sf),
                        periods=float(sf["gate_periods"]), taper=float(sf["taper"]), floor=float(sf["floor"]))
        phase = 2.0 * np.pi * f0 * np.concatenate([np.asarray(fit["tx_profile_us"]), np.asarray(fit["rx_profile_us"])])
        wires.append({"position_mm": [float(v) / 1e3 for v in fit["position_um"]], "level_db": t["level_db"],
                      "coherence": fit["coherence"], "t_off_us": fit["t_off_us"],
                      "screen_rms_rad": float(np.sqrt(np.nanmean(phase**2))), "n_elements": int(np.isfinite(phase).sum()),
                      "phase": phase})
    return {"wires": wires, "image": {k: v for k, v in found.items() if k != "targets"}}


def pairs(wires: list, min_common: int = 40) -> list:
    """For every two wires: separation, and the RMS difference of their screens over the
    elements both see (the mean difference, a common phase, taken out)."""
    out = []
    for i in range(len(wires)):
        for j in range(i + 1, len(wires)):
            a, b = wires[i]["phase"], wires[j]["phase"]
            both = np.isfinite(a) & np.isfinite(b)
            if both.sum() < min_common:
                continue
            d = np.angle(np.exp(1j * (a[both] - b[both])))
            d = np.angle(np.exp(1j * (d - np.angle(np.mean(np.exp(1j * d))))))
            pi, pj = np.asarray(wires[i]["position_mm"]), np.asarray(wires[j]["position_mm"])
            own = float(np.sqrt(np.mean(a[both] ** 2) + np.mean(b[both] ** 2)))
            out.append({"wires": [i, j], "separation_mm": float(np.linalg.norm(pi - pj)),
                        "lateral_mm": float(abs(pi[0] - pj[0])), "axial_mm": float(abs(pi[2] - pj[2])),
                        "difference_rms_rad": float(np.sqrt(np.mean(d**2))), "n_common": int(both.sum()),
                        "if_unrelated_rad": own, "ratio_to_unrelated": float(np.sqrt(np.mean(d**2)) / own)})
    return sorted(out, key=lambda p: p["separation_mm"])


def analyse(rec: RawRecording, sf: dict) -> dict:
    """The screens of a recording's wires and how they differ. A maximum of the image whose fit
    has a coherence under ``min_coherence`` is not a wire (speckle peaks fit to a few percent):
    it is listed and left out of the pairs."""
    got = screens(rec, sf)
    for w in got["wires"]:
        w["usable"] = bool(w["coherence"] >= float(sf["min_coherence"]))
    table = pairs([w for w in got["wires"] if w["usable"]])
    for w in got["wires"]:
        del w["phase"]
    diff = np.array([p["difference_rms_rad"] for p in table])
    ratio = np.array([p["ratio_to_unrelated"] for p in table])
    sep = np.array([p["separation_mm"] for p in table])
    near = sep <= float(sf["near_mm"])
    return {"probe": rec.meta.get("probe"), "file": rec.meta.get("file"), "c_m_s": float(start_speed(rec, sf).to("m/s").magnitude),
            "wires": got["wires"], "n_usable": int(sum(w["usable"] for w in got["wires"])), "pairs": table,
            "image": got["image"],
            "screen_rms_rad_mean": (float(np.mean([w["screen_rms_rad"] for w in got["wires"] if w["usable"]]))
                                    if any(w["usable"] for w in got["wires"]) else None),
            "difference_rms_rad_median": float(np.median(diff)) if diff.size else None,
            "difference_rms_rad": {"all": float(np.mean(diff)) if diff.size else None,
                                   "near": float(np.mean(diff[near])) if near.any() else None,
                                   "far": float(np.mean(diff[~near])) if (~near).any() else None},
            "ratio_to_unrelated": {"all": float(np.mean(ratio)) if ratio.size else None,
                                   "near": float(np.mean(ratio[near])) if near.any() else None,
                                   "far": float(np.mean(ratio[~near])) if (~near).any() else None},
            "n_pairs": {"near": int(near.sum()), "far": int((~near).sum())},
            "nearest_pair_mm": float(sep.min()) if sep.size else None}
