"""E32: is the entry noise of a real array white and Gaussian, and does the estimator find
features in it?

Three samples of matrices that should hold noise and nothing else, each under range gates at
many depths of a still phantom:

  A  frames        (Y_f - Y_g) / sqrt 2 for pairs of frames: what a lock-in between blocks sees
  B  reciprocity   Y against its transpose after one complex ratio per element (one frame)
  C  Hadamard      the Hadamard-encoded acquisition, decoded, against the element-by-element one

and three questions asked of each (the marks of docs/studies/public_recordings.md):

  1  median correlation between receive channels, against 0.05
  2  excess kurtosis of the real and imaginary parts, against 0.2
  3  features the estimator peels from 200 matrices at its 14 dB gate, against 3
     (not asked of B: an antisymmetric matrix is orthogonal to every template of an aperture
     that transmits and receives on the same elements; the body shows the evidence is zero)

The estimator is the harness's own: ``estimator.peel`` configured from the config's
``estimator`` and ``scene`` blocks (base.yaml's, the E6 estimator) on the ``Operator`` of the
recorded array with the modelled null. Beside every number is what white Gaussian noise gives
through the same code.
"""

from __future__ import annotations

import numpy as np

from asterism.estimator.peel import peel
from asterism.estimator.whiten import build_whitener
from asterism.forward.psf import measure_psf
from asterism.geometry.na import k_max
from asterism.io.recording import RawRecording
from asterism.units import Q_

from .ladder import peel_config
from .real_data import operator_from_recording
from .real_measures import excess_kurtosis, median_offdiagonal, receive_correlation, reciprocity_residual


def range_gates(rec: RawRecording, n: int, periods: float, fraction: float = 0.8) -> list:
    """``n`` gates of ``periods`` periods of f0, side by side without overlap, centred evenly
    over the middle ``fraction`` of the record."""
    fs, f0 = float(rec.fs.to("MHz").magnitude), float(rec.f0.to("MHz").magnitude)
    first = float(np.max(rec.t0.to("us").magnitude))
    last = float(np.min(rec.t0.to("us").magnitude)) + rec.n_samples / fs
    span = float(fraction) * (last - first)
    length = float(periods) / f0
    if int(n) * length > span:
        raise ValueError(f"{n} gates of {length:.2f} us do not fit in {span:.1f} us without overlap "
                         f"({int(span // length)} do)")
    start = first + 0.5 * (1.0 - float(fraction)) * (last - first)
    centres = start + (np.arange(int(n)) + 0.5) * span / int(n)
    return [Q_([float(c - length / 2), float(c + length / 2)], "us") for c in centres]


def gated_frames(rec: RawRecording, gates: list, frames, taper: float) -> np.ndarray:
    """(gates, frames, M, Q): the matrix of every frame under every gate, one firing per entry."""
    return np.stack([np.stack([rec.to_matrix(int(fr), gate=g, taper=taper, overlap="first") for fr in frames])
                     for g in gates])


def estimator_for(rec: RawRecording, cfg: dict, op_cfg: dict) -> dict:
    """The harness's operator, modelled null, width and peel configuration for the recorded array."""
    depth = Q_(float(op_cfg["depth_mm"]), "mm")
    op = operator_from_recording(rec, depth, Q_([float(v) for v in op_cfg["roi_mm"]], "mm"))
    pos = op.aperture_tx.positions.to("um").magnitude
    half = 0.5 * float(np.ptp(pos[:, 0]))
    na = float(half / np.hypot(half, float(depth.to("um").magnitude)))
    lam_um = float(op.lam.to("um").magnitude)
    whitener = build_whitener(op, Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm"), k_max(op.lam, na))
    w_par = 0.51 * lam_um / (2.0 * na)
    rep = measure_psf(op.aperture_tx, op.aperture_rx, Q_([0.0, 0.0, float(depth.to("um").magnitude)], "um"), op.lam,
                      Q_(np.linspace(-12.0 * w_par, 12.0 * w_par, 4801), "um"), na)
    return {"op": op, "whitener": whitener, "grid": Q_(op.grid, "um"), "w": rep.w_2way, "pc": peel_config(cfg),
            "info": {"na": na, "lambda_um": lam_um, "w_2way_um": float(rep.w_2way.to("um").magnitude),
                     "n_nodes": int(op.n_nodes), "n_clutter_modes": int(whitener.n_clutter_modes),
                     "gate_z_db": float(cfg["estimator"]["gate_z_db"]), "kinds": list(cfg["scene"]["kinds"])}}


def count_features(mats: np.ndarray, est: dict) -> dict:
    """The estimator on each matrix of ``mats`` (K, M, Q), with sigma its own RMS modulus."""
    counts, peaks = [], []
    for n in mats:
        sigma = float(np.sqrt(np.mean(np.abs(n) ** 2)))
        tr = peel(n, est["op"], est["whitener"], est["grid"], sigma, est["w"], est["pc"])
        counts.append(int(tr.ell))
        peaks.append(float(tr.residual_snr_db[0]))
    return {"n_matrices": len(counts), "features": int(np.sum(counts)), "matrices_with_a_feature": int(np.sum(np.asarray(counts) > 0)),
            "noise_peak_db": {"mean": float(np.mean(peaks)), "p99": float(np.percentile(peaks, 99)), "max": float(np.max(peaks))}}


def describe(mats: np.ndarray, groups: np.ndarray, marks: dict, est: dict | None) -> dict:
    """The three questions for one sample of matrices (K, M, Q), ``groups`` (K,) its gates."""
    corr = receive_correlation(mats)
    n_rows = mats.shape[0] * mats.shape[1]
    adjacent = float(np.median(np.diagonal(corr, offset=1)))
    rho = median_offdiagonal(corr)
    kurt = excess_kurtosis(mats, groups)
    out = {"n_matrices": int(mats.shape[0]),
           "correlation": {"measured": rho, "mark": float(marks["correlation"]), "passed": bool(rho < float(marks["correlation"])),
                           "independent_value": float(np.sqrt(np.log(2.0) / n_rows)), "adjacent_channels": adjacent,
                           "largest": float(np.max(corr[np.triu_indices(corr.shape[0], k=1)]))},
           "kurtosis": {"measured": kurt, "mark": float(marks["kurtosis"]), "passed": bool(abs(kurt) <= float(marks["kurtosis"]))}}
    if est is not None:
        feats = count_features(mats, est)
        out["features"] = {"measured": feats["features"], "mark": int(marks["features"]),
                           "passed": bool(feats["features"] <= int(marks["features"])), **feats}
    return out


def samples(rec: RawRecording, had: RawRecording, ns: dict) -> dict:
    """The three noise samples and what they were made from."""
    taper = float(ns["taper"])
    gates = range_gates(rec, int(ns["n_gates"]), float(ns["gate_periods"]), float(ns["record_fraction"]))
    pairs = [tuple(int(v) for v in p) for p in ns["frame_pairs"]]
    frames = sorted({f for p in pairs for f in p})
    Y = gated_frames(rec, gates, frames, taper)                                     # (G, F, M, Q)
    at = {f: i for i, f in enumerate(frames)}
    A = np.stack([(Y[g, at[a]] - Y[g, at[b]]) / np.sqrt(2.0) for g in range(len(gates)) for a, b in pairs])
    groups_a = np.repeat(np.arange(len(gates)), len(pairs))
    B = np.stack([reciprocity_residual(Y[g, 0])[0] for g in range(len(gates))])
    h_frames = [int(f) for f in ns["hadamard_frames"]]
    C, scale, alike, own = [], [], [], []
    for g, gate in enumerate(gates):
        decoded = [had.to_matrix(f, gate=gate, taper=taper, overlap="first") for f in h_frames]
        for f, yh in zip(h_frames, decoded):
            yf = Y[g, at[f]]
            a = np.vdot(yf, yh) / np.vdot(yf, yf)
            C.append(yh - a * yf)
            scale.append(a)
            alike.append(abs(np.vdot(yf, yh)) / (np.linalg.norm(yf) * np.linalg.norm(yh)))
        own.append(float(np.mean(np.abs(decoded[0] - decoded[1]) ** 2) / 2.0))      # the decoded matrix's own noise
    groups_c = np.repeat(np.arange(len(gates)), len(h_frames))
    signal = np.mean(np.abs(Y) ** 2, axis=(1, 2, 3))                               # per gate, signal + noise
    noise = np.array([np.mean(np.abs(A[groups_a == g]) ** 2) for g in range(len(gates))])
    info = {"gates_us": [[float(v) for v in g.to("us").magnitude] for g in gates],
            "entry_snr_db": [float(10 * np.log10(max(s - n, 1e-300) / n)) for s, n in zip(signal, noise)],
            "noise_rms_counts_us": [float(np.sqrt(n)) for n in noise],
            "reciprocity_over_frame_noise_db": [float(10 * np.log10(np.mean(np.abs(B[g]) ** 2) / noise[g]))
                                                for g in range(len(gates))],
            "hadamard_over_frame_noise_db": [float(10 * np.log10(np.mean(np.abs(np.asarray(C)[groups_c == g]) ** 2) / noise[g]))
                                             for g in range(len(gates))],
            "hadamard_scale_abs": [float(np.mean(np.abs(scale))), float(np.min(np.abs(scale))), float(np.max(np.abs(scale)))],
            # how alike the decoded Hadamard matrix and the element-by-element one are, gate by gate
            "hadamard_fsa_correlation": [float(np.mean(alike[g * len(h_frames):(g + 1) * len(h_frames)]))
                                         for g in range(len(gates))],
            # the decoded matrix's own frame-to-frame noise against one firing's: 1 / elements if the code is linear
            "hadamard_own_noise_db": [float(10 * np.log10(own[g] / noise[g])) for g in range(len(gates))],
            "hadamard_own_noise_predicted_db": float(-10 * np.log10(had.n_elements)),
            "first_last_frame_correlation": [float(abs(np.vdot(Y[g, 0], Y[g, -1])) / (np.linalg.norm(Y[g, 0]) * np.linalg.norm(Y[g, -1])))
                                             for g in range(len(gates))]}
    return {"A": (A, groups_a), "B": (B, np.arange(len(gates))), "C": (np.stack(C), groups_c), "info": info}
