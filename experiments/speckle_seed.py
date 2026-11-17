"""E33: the singular spectrum of gated speckle, real against simulated.

Real: the matrix of one frame of a recording under a range gate (``real``), its participation
ratio and 90 %-energy rank, the band of its echo and, where the recording has a second frame,
its entry SNR.

Simulated, one draw per seed (``run_seed``; the sweep driver runs the draws): scatterers
filling what the same gate admits for the same array (``real_data.gate_volume``), through the
harness's own point-scatterer model (``real_measures.gated_matrix``: synth.fmc and the front
end with the sum over samples done once), a Gaussian pulse of the measured band, and white
noise at the measured entry SNR. Beside it the same draw without the noise, and the harness's
line model: scatterers on one lateral line at the gate's depth.

What the body needs of the real matrix reaches the seeds through ``speckle.measured`` in the
cell's config, so it is part of the cell's hash.
"""

from __future__ import annotations

import numpy as np

from asterism.forward.noise import sample
from asterism.synth.fmc import Pulse
from asterism.synth.scatter import diffuse
from asterism.units import Q_

from .real_data import ROOT, gate_volume, open_recording, subset
from .real_measures import echo_band, gated_matrix, safe_fs, spectrum

MARGIN_SIGMAS = 4.0          # a scatterer whose echo centre is this many pulse sigmas outside the gate is left out
DEAD_FRACTION = 0.01         # an element is dead if its row AND its column carry under this of the median energy


def recording_for(cfg: dict, case: dict):
    """The recording of a case, header only; a sub-array when the case names a stride."""
    rec = open_recording(case["key"], ROOT / str(cfg["recordings"].get("dir", "data/external/recordings")))
    stride = case.get("stride")
    if stride:
        side = int(round(np.sqrt(rec.n_elements)))
        pick = np.arange(0, side, int(stride))
        rec = rec.select((pick[None, :] + side * pick[:, None]).ravel())           # every stride-th row and column
    return rec


def gate_at(rec, depth_mm: float, periods: float) -> Q_:
    """The range gate ``periods`` periods long centred on the two-way time of ``depth_mm`` at the
    scanner's sound speed: a gate is a time, whatever the medium's speed turns out to be."""
    centre = 2.0 * float(depth_mm) / float(rec.c.to("mm/us").magnitude)
    half = 0.5 * float(periods) / float(rec.f0.to("MHz").magnitude)
    return Q_([centre - half, centre + half], "us")


def dead_elements(Y: np.ndarray) -> np.ndarray:
    row, col = np.sum(np.abs(Y) ** 2, axis=1), np.sum(np.abs(Y) ** 2, axis=0)
    return (row < DEAD_FRACTION * np.median(row)) & (col < DEAD_FRACTION * np.median(col))


def real(cfg: dict, case: dict) -> dict:
    """What the recording holds under the case's gate, and what the simulation needs of it."""
    sp = cfg["speckle"]
    rec = recording_for(cfg, case)
    gate = gate_at(rec, float(case["depth_mm"]), float(sp["gate_periods"]))
    taper = float(sp["taper"])
    Y = rec.to_matrix(0, gate=gate, taper=taper, overlap="first")
    dead = dead_elements(Y)
    live = np.flatnonzero(~dead)
    out = {"key": case["key"], "depth_mm": float(case["depth_mm"]), "n_elements": int(live.size),
           "dead": [int(i) for i in np.flatnonzero(dead)], "gate_us": [float(v) for v in gate.magnitude],
           **spectrum(Y[np.ix_(live, live)]), "band": echo_band(rec, 0, gate, taper=taper),
           "c_m_s": float(case.get("c_m_s") or rec.c.to("m/s").magnitude), "snr_power": None, "frames": []}
    noise = None
    if rec.n_frames >= 2:
        Y1 = rec.to_matrix(1, gate=gate, taper=taper, overlap="first")
        noise = float(np.mean(np.abs((Y - Y1)[np.ix_(live, live)]) ** 2) / 2.0)
        out["noise_from"] = "the difference of frames 0 and 1"
    elif case.get("noise_depth_mm") is not None:
        # one frame: a gate of the same length where the record has fallen to a floor that no
        # longer changes with depth, taken to be noise (said in the config; the file cannot confirm it)
        deep = rec.to_matrix(0, gate=gate_at(rec, float(case["noise_depth_mm"]), float(sp["gate_periods"])),
                             taper=taper, overlap="first")
        noise = float(np.mean(np.abs(deep[np.ix_(live, live)]) ** 2))
        out["noise_from"] = f"a gate at {float(case['noise_depth_mm']):g} mm, where the record is flat with depth"
    if noise is not None:
        power = float(np.mean(np.abs(Y[np.ix_(live, live)]) ** 2))
        out["snr_power"] = max((power - noise) / noise, 1e-3)              # at or under the noise: all but noise
        out["entry_snr_db"] = float(10 * np.log10(out["snr_power"]))
    if rec.n_frames >= 2:
        out["frames"] = [spectrum(rec.to_matrix(f, gate=gate, taper=taper, overlap="first")[np.ix_(live, live)])
                         for f in range(1, min(rec.n_frames, int(sp.get("frames_reported", 4))))]
    return out


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw) for one simulated draw of the case in ``speckle.measured``."""
    sp = cfg["speckle"]
    m = sp["measured"]
    rec = recording_for(cfg, m["case"])
    ap = rec.aperture
    if m["dead"]:
        ap = subset(ap, np.setdiff1d(np.arange(ap.n_elements), m["dead"]))
    rng = np.random.default_rng(int(seed))
    gate, c, bw = Q_(m["gate_us"], "us"), Q_(float(m["c_m_s"]), "m/s"), float(m["bandwidth"])
    pulse = Pulse(rec.f0, bw)
    fs = safe_fs(rec.fs, rec.f0, bw)
    line = bool(np.ptp(ap.positions.magnitude[:, 1]) == 0)
    n = int(sp["n_scatterers_plane"] if line else sp["n_scatterers_volume"])
    medium = gate_volume(ap, gate, c, n, rng, margin=Q_(MARGIN_SIGMAS * pulse.sigma_t_us, "us"))
    Y = gated_matrix(ap, medium, fs, rec.f0, c, gate, taper=float(sp["taper"]), bandwidth=bw)
    clean = spectrum(Y)
    noisy = clean
    if m.get("snr_power") is not None:
        sigma = float(np.sqrt(np.mean(np.abs(Y) ** 2) / float(m["snr_power"])))
        noisy = spectrum(Y + sample(Y.shape, sigma, rng))
    # the harness's medium: scatterers on one lateral line through the gate's depth
    x = ap.positions.to("um").magnitude[:, 0]
    depth = Q_(0.5 * float(c.to("um/us").magnitude) * float(np.mean(gate.magnitude)), "um")
    reach = float(depth.magnitude)
    on_line = diffuse(Q_([x.min() - reach, x.max() + reach], "um"), depth, int(sp["n_scatterers_line"]), rng)
    lined = spectrum(gated_matrix(ap, on_line, fs, rec.f0, c, gate, taper=float(sp["taper"]), bandwidth=bw))
    record = {"seed": int(seed), "participation_ratio": noisy["participation_ratio"], "rank_90": noisy["rank_90"],
              "participation_ratio_clean": clean["participation_ratio"], "rank_90_clean": clean["rank_90"],
              "participation_ratio_line": lined["participation_ratio"], "rank_90_line": lined["rank_90"],
              "n_scatterers": n, "n_elements": int(ap.n_elements), "fs_mhz": float(fs.to("MHz").magnitude)}
    return record, {"positions_bounds_um": np.array([medium.positions.magnitude.min(axis=0),
                                                     medium.positions.magnitude.max(axis=0)])}


def summarise(records: list) -> dict:
    out = {"n_draws": len(records)}
    for name in ("participation_ratio", "rank_90", "participation_ratio_clean", "rank_90_clean",
                 "participation_ratio_line", "rank_90_line"):
        v = np.array([r[name] for r in records], dtype=float)
        out[name] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
                     "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan")}
    return out
