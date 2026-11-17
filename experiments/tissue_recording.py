"""Recordings written by the harness's own tissue simulator, to test the analysis of a recording on.

NOT the rehearsal's generator. P08's recordings are written by another author from
docs/protocols/P08_generator_brief.md, and the analysis must not see that code. This module is the
harness's tissue model (``asterism.tissue``: scatterers on the focal line, frames exact in the bulk
motion and first order in the small fields) driven the way the brief describes a recording, so that
experiments/recording_analysis.py can be tested on files of the same format with a known scene:

* an array of ``n_elements`` drawn uniformly over the aperture of NA 0.3 at 40 mm and sorted; its
  positions go into the header (the true ones equal them: no jitter here);
* one speckle medium (complex reflectivities, ``scatterers_per_node`` per 50 um node over +-30 mm),
  the same in every mount, shifted laterally by the mount's pose;
* per mount: a skull screen (log-normal 0.3, uniform phase) and a calibration file holding it
  times (1 + eps e), e unit complex Gaussian; the stimulus in epochs of 0.5 s on and 0.5 + U(0, 0.5)
  s off; the tissue's response, the command delayed by ``latency_s`` through a first-order lag
  ``tau_s``; heartbeat (1.1 Hz, two overtones) and breathing (0.25 Hz), rates wandering by 5 %, of
  rms ``bulk_um``; a band-limited clutter displacement (k <= 0.18 cycles/mm, ``clutter_nm`` rms)
  held for ``clutter_hold_blocks``; the patches following the response; white noise per entry and
  block (E|n|^2 = sigma^2); dead receive elements zeroed and listed;
* the noise is set by ``rho_db``: a 12 nm patch one width across, on axis, in the ensemble mean
  square over speckle, over the per-entry noise of a balanced on/off difference of mount 0 (the
  generator brief's definition; tissue_ladder.level0_rms).

``write_scenario`` writes ``mount{0..3}.npz`` and ``calibration_mount{0..3}.json`` and returns the
scenario's truth in the schema of the generator brief. A patch's ``snr_db`` there is its own
on-minus-off matrix norm in mount 0 (noise-free, at rest) over the per-entry noise of that
difference, the definition P08's mark 2 states.

Draw order from ``default_rng(seed)``: layout, scatterers; then per mount: screen, calibration
error, stimulus, heartbeat, breathing, clutter, noise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from asterism.acquisition.schedule import held, rhythm, stimulus
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.noise import sample
from asterism.forward.operator import Operator
from asterism.forward.skull import sample_screen
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.io.recording import FORMAT, MatrixRecording
from asterism.synth.scatter import Scatterers, diffuse
from asterism.tissue.fields import modes_at
from asterism.tissue.frames import build
from asterism.tissue.scene import Patch, Tissue, profile
from asterism.units import Q_

from .e19_seed import n_nodes_for

F0_MHZ, C_M_S, DEPTH_MM, NA, HALF_ROI_MM, SPACING_UM = 2.0, 1540.0, 40.0, 0.30, 30.0, 50.0
K_C = Q_(0.18, "cycle_per_mm")
GAIN_SIGMA = 0.3


@dataclass(frozen=True)
class Spec:
    n_elements: int = 32
    blocks: tuple = (1200, 400, 400, 400)       # mapping mount, then the remounts
    block_s: float = 0.02
    patches: tuple = ()                          # ({"x_um": ..., "level": ...}, ...): w / 2**level across,
                                                 # height_nm * 0.5**level (and "height_nm" / "extent_um" to override)
    rho_db: float = 55.0
    bulk_um: tuple = (5.0, 10.0)                 # heartbeat, breathing: rms
    clutter_nm: float = 8.0
    clutter_hold_blocks: int = 10
    tau_s: float = 0.05
    latency_s: float = 0.0
    eps_cal: float = 5e-3
    pose_um: tuple = (0.0, 150.0, -200.0, 80.0)
    dead_rx: tuple = (3,)
    scatterers_per_node: int = 2
    w_um: float = 1084.0
    height_nm: float = 12.0
    profile: str = "gaussian"
    on_off_jitter_s: tuple = (0.5, 0.5, 0.5)


def _patches(spec: Spec) -> list:
    out = []
    for p in spec.patches:
        lv = int(p.get("level", 0))
        out.append(Patch(Q_(float(p["x_um"]), "um"), Q_(float(p.get("extent_um", spec.w_um / 2.0**lv)), "um"),
                         float(p.get("height_nm", spec.height_nm * 0.5**lv)), lv, str(p.get("profile", spec.profile))))
    return out


def _sigma_diff(opD: DisplacementOperator, spec: Spec) -> float:
    """Per-entry noise of a balanced on/off difference that puts a 12 nm patch one width across, on
    axis, at ``rho_db`` in the ensemble mean square over speckle (tissue_ladder.level0_rms)."""
    grid = opD.grid
    p = profile(grid, 0.0, spec.w_um, spec.profile)
    keep = p > 1e-6
    n2 = np.array([float(np.linalg.norm(opD.point_response(float(x))) ** 2) for x in grid[keep]])
    norm = float(spec.height_nm * np.sqrt(np.sum(p[keep] ** 2 * n2) * opD.dx))
    return norm / 10.0 ** (float(spec.rho_db) / 20.0)


def _response(sched, spec: Spec) -> np.ndarray:
    """The command delayed by the latency, through the lag (the schedule's own recursion)."""
    lag = int(round(float(spec.latency_s) / spec.block_s))
    cmd = np.r_[np.zeros(lag), sched.commanded[:sched.commanded.size - lag]] if lag else sched.commanded
    a = float(-np.expm1(-spec.block_s / spec.tau_s))
    out, r = np.empty(cmd.size), 0.0
    for b, c in enumerate(cmd):
        r = r + (c - r) * a
        out[b] = r
    return out


def write_scenario(folder, spec: Spec, seed: int) -> dict:
    """Write one scenario (four mounts and their calibration files) into ``folder``; return its truth."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    lam = wavelength(Q_(F0_MHZ, "MHz"), Q_(C_M_S, "m/s"))
    z = Q_(DEPTH_MM, "mm")
    ap = random_sparse(int(spec.n_elements), aperture_from_na(NA, z), rng)
    M = ap.n_elements
    op0 = Operator(ap, ap, lam, z, Q_([-HALF_ROI_MM, HALF_ROI_MM], "mm"), spacing=Q_(SPACING_UM, "um"))
    medium = diffuse(op0.roi, z, int(spec.scatterers_per_node) * op0.n_nodes, rng, complex_chi=True)
    patches = _patches(spec)
    on_s, off_s, jitter_s = (float(v) for v in spec.on_off_jitter_s)
    dead = [int(i) for i in spec.dead_rx]
    pos = ap.positions.to("um").magnitude.tolist()
    normals = np.asarray(ap.normals, dtype=float).tolist()
    truth = {"kind": "patches" if patches else "empty", "patches": [], "pose_um": [float(p) for p in spec.pose_um],
             "calibration_eps": float(spec.eps_cal), "sound_speed_m_s": C_M_S, "element_jitter_um": [0.0, 0.0],
             "response": {"latency_s": float(spec.latency_s), "lag_s": float(spec.tau_s)},
             "bulk_um": [float(v) for v in spec.bulk_um], "clutter_hold_s": float(spec.clutter_hold_blocks * spec.block_s),
             "surprise": None, "artefact": None}
    sigma_block = None
    for k, n_blocks in enumerate(spec.blocks):
        n_blocks = int(n_blocks)
        screen = sample_screen(1, M, M, GAIN_SIGMA, rng)
        g_tx, g_rx = screen.gain_tx[0], screen.gain_rx[0]
        e = (rng.normal(size=(2, M)) + 1j * rng.normal(size=(2, M))) / np.sqrt(2.0)
        cal = {"gain_tx": g_tx * (1.0 + spec.eps_cal * e[0]), "gain_rx": g_rx * (1.0 + spec.eps_cal * e[1])}
        sched = stimulus(n_blocks, spec.block_s, rng, on_s=on_s, off_s=off_s, jitter_s=jitter_s, tau_s=spec.tau_s)
        card = rhythm(sched.t_s, 1.1, rng, rate_wander=0.05, harmonics=(1.0, 0.5, 0.25))
        breath = rhythm(sched.t_s, 0.25, rng, rate_wander=0.05)
        U = 1e3 * (float(spec.bulk_um[0]) * card + float(spec.bulk_um[1]) * breath)          # nm
        shift = float(spec.pose_um[k])
        moved = Scatterers(Q_(medium.positions.to("um").magnitude + np.array([shift, 0.0, 0.0]), "um"), medium.chi)
        tissue = Tissue(ap, lam, moved, g_tx, g_rx)
        if k == 0:
            n_on = int(np.sum(sched.commanded > 0.5))
            sigma_diff = _sigma_diff(DisplacementOperator(op0.with_gains(g_tx, g_rx)), spec)
            sigma_block = sigma_diff * np.sqrt(n_blocks) / 2.0
            realised = sigma_block * np.sqrt(1.0 / max(n_on, 1) + 1.0 / max(n_blocks - n_on, 1))
            for p in patches:
                at_rest = np.linalg.norm(tissue.patch_change(p))
                truth["patches"].append({"x_um": float(p.x.to("um").magnitude), "extent_um": float(p.extent.to("um").magnitude),
                                         "height_nm": float(p.height_nm), "profile": p.profile, "level": int(p.level),
                                         "snr_db": float(20.0 * np.log10(at_rest / realised))})
            truth["noise_sigma_block"] = float(sigma_block)
        x_s = tissue.x_um
        modes = modes_at(x_s, op0.grid, K_C)
        weights = [m for m in modes] + [Patch(Q_(float(p.x.to("um").magnitude) + shift, "um"), p.extent, p.height_nm, p.level,
                                              p.profile).weight(x_s) for p in patches]
        u_max = 1.02 * float(np.max(np.abs(U))) if np.any(U) else 0.0
        fm = build(tissue, np.stack(weights), [f"f{i}" for i in range(len(weights))], u_max_nm=u_max,
                   k=n_nodes_for(u_max, float(lam.to("nm").magnitude)))
        scale = float(spec.clutter_nm) / np.sqrt(1.0 + (modes.shape[0] - 1) / 2.0)          # as forward.clutter.sample_field
        coef = np.concatenate([scale * held(n_blocks, int(spec.clutter_hold_blocks), modes.shape[0], rng).T,
                               np.repeat(_response(sched, spec)[:, None], len(patches), axis=1)], axis=1)
        frames = fm.courses(U, coef) @ fm.patterns()
        frames = (frames + sample(frames.shape, sigma_block, rng)).reshape(n_blocks, M, M)
        frames[:, :, dead] = 0.0
        header = {"format": FORMAT, "f0_mhz": F0_MHZ, "c_m_s": C_M_S, "tx_positions_um": pos, "tx_normals": normals,
                  "rx_positions_um": pos, "rx_normals": normals, "block_s": [float(t) for t in sched.t_s - sched.t_s[0]],
                  "block_state": [float(c) for c in sched.commanded], "dead_tx": [], "dead_rx": dead,
                  "unit": "a.u.", "source": "simulated"}
        MatrixRecording(header, frames.astype(np.complex64)).save(folder / f"mount{k}.npz")
        (folder / f"calibration_mount{k}.json").write_text(json.dumps(
            {side: [[float(v.real), float(v.imag)] for v in cal[side]] for side in ("gain_tx", "gain_rx")}), encoding="utf-8")
    return truth
