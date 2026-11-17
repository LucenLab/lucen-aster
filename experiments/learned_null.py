"""E34: a null learned from repeated resting frames of a living animal.

Assumption 6 of docs/ASSUMPTIONS.md: the clutter null is learned from the recording. What a
recording of ten frames allows: take the matrix of every frame under one range gate, learn the
directions of frame-to-frame variation on half the frames (their deviations from their own
mean, as vectors in matrix space: at most one direction fewer than there are frames), and ask
how much of the other half's deviation those directions remove.

    rejection R = 20 log10(||D_test|| / ||(1 - P) D_test||),   D_test = Y_test - mean(Y_train)

The most a null could do is leave the noise of the test frame and of the training mean:

    limit L = 20 log10(||D_test|| / (sigma sqrt(n_test M Q (1 + 1 / n_train)))),

with sigma the noise of one firing's entry, read from the pairs the multiplexed probe measured
twice in a frame (``real_data.duplicate_pairs``). The mark is on L - R.
"""

from __future__ import annotations

import numpy as np

from asterism.io.recording import RawRecording
from asterism.units import Q_

from .real_data import duplicate_elements, duplicate_pairs


def frames_under_gate(rec: RawRecording, gate, taper: float) -> tuple:
    """((frames, M, Q) matrices with one firing per entry, noise variance of one entry from the
    pairs measured twice, or None when the probe measured none twice)."""
    mats, var = [], []
    twice = duplicate_elements(rec).size > 0
    for f in range(int(rec.n_frames)):
        entries = rec.event_matrix(f, gate=gate, taper=taper)
        mats.append(rec.assemble(entries, "first"))
        if twice:
            a, b = duplicate_pairs(rec, entries)
            var.append(float(np.mean(np.abs(a - b) ** 2) / 2.0))
    return np.stack(mats), (float(np.mean(var)) if var else None)


def second_difference_variance(Y: np.ndarray) -> float:
    """Noise variance of one entry from (Y_{f-1} - 2 Y_f + Y_{f+1}) / sqrt 6: an upper bound, since
    anything but a steady drift between frames is counted as noise."""
    d = (Y[:-2] - 2.0 * Y[1:-1] + Y[2:]) / np.sqrt(6.0)
    return float(np.mean(np.abs(d) ** 2))


def split_rejection(Y: np.ndarray, train, test, var: float) -> dict:
    n_train, n_test = len(train), len(test)
    mean = Y[train].mean(axis=0)
    d_train = (Y[train] - mean).reshape(n_train, -1)
    d_test = (Y[test] - mean).reshape(n_test, -1)
    _, s, vh = np.linalg.svd(d_train, full_matrices=False)
    total = float(np.linalg.norm(d_test))
    by_rank = []
    for r in range(1, n_train):
        basis = vh[:r]
        left = d_test - (d_test @ basis.conj().T) @ basis
        by_rank.append(float(20 * np.log10(total / np.linalg.norm(left))))
    floor = float(np.sqrt(var * n_test * Y.shape[1] * Y.shape[2] * (1.0 + 1.0 / n_train)))
    return {"train": [int(v) for v in train], "test": [int(v) for v in test], "rejection_db_by_rank": by_rank,
            "rejection_db": by_rank[-1], "limit_db": float(20 * np.log10(total / floor)),
            "shortfall_db": float(20 * np.log10(total / floor)) - by_rank[-1],
            "training_singular_values": [float(v / s[0]) for v in s[:n_train - 1]],
            "deviation_over_matrix_db": float(20 * np.log10(total / np.linalg.norm(Y[test])))}


def analyse(rec: RawRecording, ln: dict) -> dict:
    """Everything E34 reports for one recording."""
    c = float(rec.c.to("mm/us").magnitude)
    half = 0.5 * float(ln["gate_periods"]) / float(rec.f0.to("MHz").magnitude)
    frames = np.arange(int(rec.n_frames))
    depths = {}
    for depth in ln["depths_mm"]:
        centre = 2.0 * float(depth) / c
        Y, var = frames_under_gate(rec, Q_([centre - half, centre + half], "us"), float(ln["taper"]))
        var_frames = second_difference_variance(Y)
        used = var if var is not None else var_frames
        ref = Y[0].reshape(-1)
        depths[f"{float(depth):g}"] = {
            "noise_source": "pairs measured twice in a frame" if var is not None else "second differences across frames",
            "noise_rms": float(np.sqrt(used)), "noise_rms_second_difference": float(np.sqrt(var_frames)),
            "entry_snr_db": (float(10 * np.log10((np.mean(np.abs(Y) ** 2) - used) / used))
                             if np.mean(np.abs(Y) ** 2) > used else None),      # None: the two firings differ as frames do
            "correlation_with_frame_0": [float(abs(np.vdot(ref, Y[f].reshape(-1))) / (np.linalg.norm(ref) * np.linalg.norm(Y[f])))
                                         for f in frames],
            "interleaved": split_rejection(Y, frames[0::2], frames[1::2], used),
            "halves": split_rejection(Y, frames[:len(frames) // 2], frames[len(frames) // 2:], used)}
    primary = depths[f"{float(ln['depth_mm']):g}"]["interleaved"]
    mark = float(ln["marks"]["shortfall_db"])
    return {"probe": rec.meta.get("probe"), "file": rec.meta.get("file"), "n_frames": int(rec.n_frames),
            "n_elements": rec.n_elements, "pairs_measured_twice": int(duplicate_elements(rec).size) * rec.n_transmits,
            "depths": depths,
            "mark": {"measured": primary["shortfall_db"], "mark": mark, "passed": bool(primary["shortfall_db"] <= mark),
                     "rejection_db": primary["rejection_db"], "limit_db": primary["limit_db"]}}
