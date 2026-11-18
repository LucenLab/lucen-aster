"""The estimator's pipeline on a recording: blocks in, features with validation verdicts out.

Until P08 the estimator was only ever handed one matrix the simulator built. An experiment hands
it a RECORDING: thousands of blocks 20 ms apart, each a full Tx-Rx matrix, the stimulus on in
some of them (``block_state``), a calibration file of per-element gains, and the nominal geometry
in the header. ``analyse_mount`` takes one mount to a map; ``analyse_scenario`` takes a mapping
mount and its remounts to features with three verdicts. Nothing here reads or needs the truth,
and nothing here imports the rehearsal's generator.

A mount, step by step (docs/protocols/P08_analysis.md gives the reasons):

1. **Operator.** The header's element positions, frequency and sound speed; a line through the
   focal depth over the ROI (``analysis``); the calibration file's gains; dead elements dropped
   from every matrix and from the operator (experiments/real_data.operator_from_recording). The
   peel runs on ``TissueOperator`` (displacement kernel; point evidence maps).
2. **Reference.** ``block_state`` through a first-order lag of the ASSUMED time constant
   (``analysis.tau_s``; no latency).
3. **Lock-in.** Least squares of every entry of the frames on [1, reference, bulk course, its
   square] (acquisition.lockin): the bulk course is the phase of each frame against the mean frame,
   the motion of the whole medium block by block. The stimulus coefficient is the matrix the peel
   gets; its noise per entry is ``coefficient_sigma`` of the noise per block.
4. **Noise and null.** Clean stimulus-off blocks (off for at least ``settle_tau`` assumed time
   constants), about their mean. Their part outside the template range (estimator.learn.
   signal_range: everything a template can see lies inside it) is white noise plus whatever
   low-rank structure is out there; the noise per entry and block is read from the median
   eigenvalue of that part against the Marchenko-Pastur median, structure above the noise edge
   set aside (``noise_sigma``; the plain mean is kept beside it for the record). Projected on the
   range, the same blocks give the learned null (estimator.learn.learn_null, told that sigma).
5. **Peel and features.** The peel (estimator.peel, ``estimator`` block) on the training receive
   channels; peels within ``cluster_radius_w`` widths of the strongest unassigned peel are one
   feature (metrics.tissue_depth's rule), after the peels within ``suppressed_radius_w`` widths of
   a candidate the split guard suppressed have been made one feature with it (the peel then takes
   that structure from its shoulders, outside the mask). A feature's position is the strength-weighted mean of
   its peels; its stated standard deviation joins the fit's (the members' CRBs) with where the
   brightness sits inside a patch (``feature``); its strength is the root sum square of the
   members' amplitudes (reflectivity x nm).
6. **Validation.** Held-out receive channels: a tenth of the live ones never reach the map; each
   feature's members, amplitudes as mapped, predict those channels through a null re-learned on
   them, and z > z(alpha) passes (validate.heldout's statistic, per feature). Bootstrap:
   validate.bootstrap on the training map, the feature's strongest peel against the null-calibrated
   threshold. Remount (``analyse_scenario``): each remount mapped the same way on all its live
   channels, registered to mount 0 from the two feature lists (validate.remount.register), and a
   feature passes when one lies within ``remount_match_w`` widths of it on a majority. VALIDATED
   means all three.

Command line, one scenario folder or a folder of them:

    python -m experiments.recording_analysis <folder> --config <yaml> --out <answers.json>
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":                   # one BLAS thread, before numpy loads: the same bytes every run
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import integrate, optimize, stats  # noqa: E402

import asterism  # noqa: E402
from asterism.acquisition.lockin import bulk_course, coefficient_sigma, design, regress  # noqa: E402
from asterism.estimator.learn import MARGIN, learn_null, signal_range  # noqa: E402
from asterism.estimator.peel import peel  # noqa: E402
from asterism.estimator.whiten import orthonormal_span  # noqa: E402
from asterism.forward.displacement import DisplacementOperator  # noqa: E402
from asterism.forward.primitives import position  # noqa: E402
from asterism.io.recording import MatrixRecording  # noqa: E402
from asterism.tissue.operator import TissueOperator  # noqa: E402
from asterism.units import Q_  # noqa: E402
from asterism.validate import bootstrap, heldout  # noqa: E402
from asterism.validate.remount import register  # noqa: E402

from .ladder import peel_config  # noqa: E402
from .real_data import operator_from_recording  # noqa: E402
from .registry import config_hash, resolve_config  # noqa: E402

ANSWERS_FORMAT = "asterism-answers-1"
NOISE_CONVENTION = "sigma per complex entry and block, E|n|^2 = sigma^2"
MIN_CLEAN_OFF = 20
# Where the brightness of a displaced patch of speckle sits. To first order an unresolved patch is
# fitted at Re(N1 / N2), N2 = sum chi_s p(x_s) and N1 = sum chi_s p(x_s) (x_s - centre): two
# independent complex Gaussians, so the offset is sigma_I * T_2 / sqrt(2) with sigma_I the rms of
# p^2 about the centre (Student t, two degrees of freedom). For a Gaussian profile of FWHM L,
# sigma_I = L / sqrt(16 ln 2) = 0.300 L, and the 95 % interval is +-0.914 L: a stated standard
# deviation of 0.466 L puts +-1.96 sigma there.
SPREAD_PER_EXTENT = 1.0 / np.sqrt(16.0 * np.log(2.0))
PLACE_PER_EXTENT = float(SPREAD_PER_EXTENT * stats.t.ppf(0.975, 2) / np.sqrt(2.0) / stats.norm.ppf(0.975))
_RANGE_CACHE: dict = {}


# ---- the pieces ----------------------------------------------------------------------------------

def reference(state, t_s, tau_s: float) -> np.ndarray:
    """(N,) the command ``state`` through a first-order lag of ``tau_s``, block by block (the
    recursion of acquisition.schedule.stimulus, with the block spacing of ``t_s``)."""
    s = np.asarray(state, dtype=float)
    t = np.asarray(t_s, dtype=float)
    dt = float(np.median(np.diff(t))) if t.size > 1 else 0.02
    a = float(-np.expm1(-dt / float(tau_s)))
    out, r = np.empty(s.size), 0.0
    for b, c in enumerate(s):
        r = r + (c - r) * a
        out[b] = r
    return out


def clean_off(state, t_s, tau_s: float, settle: float) -> np.ndarray:
    """(N,) bool: the stimulus is off and has been off for at least ``settle`` x ``tau_s`` (time
    since the first off block after an on-epoch; the start of the recording counts as one)."""
    s = np.asarray(state, dtype=float) > 0.5
    t = np.asarray(t_s, dtype=float)
    since = np.full(s.size, -np.inf)
    end = float(t[0]) if t.size else 0.0
    for b in range(s.size):
        if s[b]:
            end = None
            continue
        if end is None:
            end = float(t[b])
        since[b] = float(t[b]) - end
    return ~s & (since >= float(settle) * float(tau_s) * (1.0 - 1e-9))


def mp_median(c: float) -> float:
    """Median of the Marchenko-Pastur law of ratio ``c`` (<= 1) and unit scale."""
    c = float(c)
    if c < 1e-9:
        return 1.0
    a, b = (1.0 - np.sqrt(c)) ** 2, (1.0 + np.sqrt(c)) ** 2

    def cdf(m):
        return integrate.quad(lambda x: np.sqrt(max((b - x) * (x - a), 0.0)) / (2.0 * np.pi * c * x), a, m, limit=200)[0]

    return float(optimize.brentq(lambda m: cdf(m) - 0.5, a, b, xtol=1e-12))


def noise_sigma(R: np.ndarray, Q: np.ndarray, *, max_blocks: int = 512, margin: float = MARGIN) -> dict:
    """The noise per entry and block from the part of the blocks ``R`` (n, D; rows are blocks)
    outside span(``Q``) (D, d).

    Up to ``max_blocks`` evenly spaced blocks (and at most half the free dimensions) give the Gram
    of that part; its eigenvalues over the D - d free dimensions follow Marchenko-Pastur with scale
    sigma^2 where they are noise. sigma^2 is their median over the MP median, after the
    eigenvalues above the noise edge (``margin`` as in estimator.learn) are set aside, repeated
    until the count settles. ``sigma_mean`` is the plain mean energy, for comparison."""
    R = np.asarray(R)
    n_all, D = R.shape
    dims = D - int(Q.shape[1])
    n = max(2, min(int(n_all), int(max_blocks), dims // 2))
    pick = np.unique(np.linspace(0, n_all - 1, n).round().astype(int))
    S = R[pick].astype(complex)
    Z = S @ Q.conj()
    G = S.conj() @ S.T - Z.conj() @ Z.T
    lam = np.sort(np.linalg.eigvalsh(G))[::-1] / dims
    total = float(np.sum(lam))
    lam = lam[lam > 1e-12 * lam[0]] if lam.size and lam[0] > 0 else lam
    spikes, s2 = 0, float(np.median(lam)) / mp_median(lam.size / dims)
    for _ in range(10):
        bulk = lam[spikes:]
        c = bulk.size / float(dims - spikes)
        s2 = float(np.median(bulk)) / mp_median(c)
        new = int(np.count_nonzero(lam > float(margin) * s2 * (1.0 + np.sqrt(c)) ** 2))
        if new == spikes:
            break
        spikes = new
    return {"sigma": float(np.sqrt(s2)), "sigma_mean": float(np.sqrt(total / pick.size)), "n_spikes": int(spikes),
            "n_blocks": int(pick.size), "dims": int(dims)}


def cluster_peels(x_um, evidence, radius_um: float, *, suppressed=(), suppressed_radius_um: float = 0.0) -> list:
    """Groups of peel indices. First, for each position the peel SUPPRESSED (a candidate the split
    guard called unresolved, masked by ``on_reject: suppress``), every peel within
    ``suppressed_radius_um`` of it: the masked structure was then peeled from its shoulders, and
    those are it. Then the strongest unassigned peel and every unassigned peel within ``radius_um``
    of it, in order of the anchors' evidence. Members are listed strongest first."""
    x = np.asarray(x_um, dtype=float)
    order = np.argsort(-np.asarray(evidence, dtype=float), kind="stable")
    free = np.ones(x.size, dtype=bool)
    groups = []
    for xs in suppressed:
        members = [int(j) for j in order if free[j] and abs(x[j] - float(xs)) <= float(suppressed_radius_um)]
        if members:
            free[members] = False
            groups.append(members)
    for i in order:
        if not free[i]:
            continue
        members = [int(j) for j in order if free[j] and abs(x[j] - x[i]) <= float(radius_um)]
        free[members] = False
        groups.append(members)
    return groups


def feature(x_um, strength, sigma_fit_um, evidence, *, w_um: float) -> dict:
    """One feature from its peels. Position: the strength-weighted mean. Stated sigma: the fit's
    (the members' CRBs through the weighted mean) and where the brightness sits inside a patch,
    PLACE_PER_EXTENT x L, with L the extent the feature is held to: at least one width (a patch
    under a resolution cell cannot be told from a point, so its extent is unknown up to w) and more
    when the peels themselves spread further (their strength-weighted rms over SPREAD_PER_EXTENT)."""
    x, a = np.asarray(x_um, dtype=float), np.asarray(strength, dtype=float)
    s, e = np.asarray(sigma_fit_um, dtype=float), np.asarray(evidence, dtype=float)
    total = float(a.sum())
    xc = float(np.sum(a * x) / total)
    fit = float(np.sqrt(np.sum(a**2 * s**2)) / total)
    spread = float(np.sqrt(np.sum(a * (x - xc) ** 2) / total))
    extent = max(float(w_um), spread / SPREAD_PER_EXTENT)
    return {"x_um": xc, "sigma_um": float(np.hypot(fit, PLACE_PER_EXTENT * extent)), "sigma_fit_um": fit,
            "extent_um": extent, "strength": float(np.sqrt(np.sum(a**2))),
            "evidence_db": float(20.0 * np.log10(max(float(e.max()), 1e-300))), "n_peels": int(x.size),
            "peel_x_um": [float(v) for v in x]}


def scenario_folders(path) -> list:
    """[path] when it holds a mapping mount, else its subfolders that do, sorted by name."""
    path = Path(path)
    if (path / "mount0.npz").exists():
        return [path]
    return sorted((p for p in path.iterdir() if p.is_dir() and (p / "mount0.npz").exists()), key=lambda p: p.name)


def load_calibration(path) -> tuple:
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(np.array([complex(re, im) for re, im in cal[side]]) for side in ("gain_tx", "gain_rx"))


def _entries(M: int, Q: int, cols) -> np.ndarray:
    """Flat (row-major) indices of the receive columns ``cols`` of an (M, Q) matrix."""
    return (np.arange(M)[:, None] * Q + np.asarray(cols, dtype=int)[None, :]).reshape(-1)


def _range(op) -> np.ndarray:
    """The template range of the UNGAINED operator ``op`` (cached per geometry; the range finder's
    seed is fixed, so this is a function of the geometry)."""
    key = (op.aperture_tx.positions.to("um").magnitude.tobytes(), op.aperture_rx.positions.to("um").magnitude.tobytes(),
           np.asarray(op.aperture_tx.normals).tobytes(), np.asarray(op.aperture_rx.normals).tobytes(),
           float(op.lam.to("um").magnitude), op.z, np.asarray(op.roi.to("um").magnitude).tobytes(), op.dx)
    if key not in _RANGE_CACHE:
        _RANGE_CACHE[key] = signal_range(DisplacementOperator(op))
    return _RANGE_CACHE[key]


# ---- one mount ------------------------------------------------------------------------------------

class Mount:
    """One mount through steps 1-5: operator, reference, lock-in, noise, null, map. ``held``:
    the receive channels (indices among the live ones) kept out of the map, or none."""

    def __init__(self, rec: MatrixRecording, gains: tuple, cfg: dict, *, hold_out: bool):
        a, v = cfg["analysis"], cfg["validate"]
        self.cfg, self.w_um = cfg, float(a["w_um"])
        h = rec.header
        if h.get("block_state") is None or h.get("block_s") is None:
            raise ValueError("a recording without block_state and block_s has no lock-in reference")
        M0, Q0 = rec.shape
        self.live_tx = np.setdiff1d(np.arange(M0), np.asarray(h.get("dead_tx") or [], dtype=int))
        self.live_rx = np.setdiff1d(np.arange(Q0), np.asarray(h.get("dead_rx") or [], dtype=int))
        half = 0.5 * float(a["roi_mm"])
        op0 = operator_from_recording(rec, Q_(float(a["focal_depth_mm"]), "mm"), Q_([-half, half], "mm"),
                                      spacing=Q_(float(cfg["operator"]["quadrature_um"]), "um"))
        g_tx, g_rx = (np.asarray(g, dtype=complex) for g in gains)
        g_tx, g_rx = g_tx[self.live_tx], g_rx[self.live_rx]
        self.op = op0.with_gains(g_tx, g_rx)
        self.top = TissueOperator(DisplacementOperator(self.op))
        M, Q = self.op.shape
        # the template range of the gained operator: the ungained range times the gains, re-orthonormalised
        Qr, _ = np.linalg.qr(np.outer(g_tx, g_rx).reshape(-1)[:, None] * _range(op0))
        self.range_dim = int(Qr.shape[1])

        # 2-3: reference and lock-in on the frames themselves
        t = np.asarray(h["block_s"], dtype=float)
        state = np.asarray(h["block_state"], dtype=float)
        Y = np.asarray(rec.matrices)[:, self.live_tx][:, :, self.live_rx].astype(complex).reshape(rec.n_blocks, -1)
        self.n_blocks = int(Y.shape[0])
        ref = reference(state, t, float(a["tau_s"]))
        mean = Y.mean(axis=0)
        u = bulk_course(mean, Y @ mean.conj())
        nuis = [u, u**2] if float(np.sqrt(np.mean(u**2))) > 1e-9 else []
        X = design(ref, nuis)
        self.Y_stim = regress(Y, X)[1].reshape(M, Q)
        self.bulk_rms_rad = float(np.sqrt(np.mean((u - u.mean()) ** 2)))

        # 4: noise and null from the clean stimulus-off blocks
        clean = clean_off(state, t, float(a["tau_s"]), float(a["settle_tau"]))
        self.n_clean_off = int(clean.sum())
        if self.n_clean_off < MIN_CLEAN_OFF:
            raise ValueError(f"{self.n_clean_off} clean stimulus-off blocks: too few to learn a null or the noise from")
        R = Y[clean]
        del Y
        R -= R.mean(axis=0)
        self.noise = noise_sigma(R, Qr, max_blocks=int(a["noise_blocks"]))
        self.sigma_block = self.noise["sigma"]
        self.sigma = coefficient_sigma(X, 1, self.sigma_block)

        # 5: the map, on the training receive channels when some are held out
        if hold_out:
            train, held = heldout.split_channels(Q, float(v["heldout_fraction"]), np.random.default_rng([int(v["seed"]), 1]))
        else:
            train, held = np.arange(Q), np.zeros(0, dtype=int)
        self.train, self.held = train, held
        self.top_t = heldout.restrict_rx(self.top, train) if held.size else self.top
        i_t = _entries(M, Q, train)
        Q_t = orthonormal_span(Qr[i_t]) if held.size else Qr
        self.W_t = learn_null((R[:, i_t] @ Q_t.conj()).T, Q_t, (M, train.size), sigma=self.sigma_block)
        self.Y_t = np.ascontiguousarray(self.Y_stim[:, train])
        self.grid = Q_(self.top.grid, "um")
        self.pc = peel_config(cfg)
        self.trace = peel(self.Y_t, self.top_t, self.W_t, self.grid, self.sigma, Q_(self.w_um, "um"), self.pc)
        if held.size:                       # a null for the held-out channels, learned on them alone
            i_h = _entries(M, Q, held)
            Q_h = orthonormal_span(Qr[i_h])
            self.i_h = i_h
            self.W_h = learn_null((R[:, i_h] @ Q_h.conj()).T, Q_h, (M, held.size), sigma=self.sigma_block)
        fits = self.trace.fits
        self.x = np.array([float(position(f.theta).to("um").magnitude) for f in fits])
        self.evidence = np.array([float(f.evidence) for f in fits])
        amp = np.array([abs(complex(f.theta.amplitude)) for f in fits])
        crb = np.array([float(f.position_std.to("um").magnitude) for f in fits])
        self.groups = cluster_peels(self.x, self.evidence, float(a["cluster_radius_w"]) * self.w_um,
                                    suppressed=[xs for xs, _ in self.trace.suppressed],
                                    suppressed_radius_um=float(a["suppressed_radius_w"]) * self.w_um)
        self.features = [feature(self.x[g], amp[g], crb[g], self.evidence[g], w_um=self.w_um) for g in self.groups]

    # -- 6: the two tests that need only this mount ----------------------------------------------
    def heldout_z(self) -> tuple:
        """(z, z_expected) per feature: its members' predictions on the held-out channels, through
        the null learned there, against the held-out data less every other feature's prediction
        (validate.heldout.z_scores, with a feature's peels taken together)."""
        if not self.groups:
            return np.zeros(0), np.zeros(0)
        B = self.W_h.basis
        y = self.Y_stim.reshape(-1)[self.i_h]
        y = y - B @ (B.conj().T @ y)
        P = []
        for g in self.groups:
            p = sum(self.top.K(self.trace.fits[k].theta).reshape(-1)[self.i_h] for k in g)
            P.append(p - B @ (B.conj().T @ p))
        P = np.stack(P, axis=1)
        r = y - P.sum(axis=1)
        norms = np.linalg.norm(P, axis=0)
        z = np.array([np.sqrt(2.0) * float(np.real(np.vdot(P[:, k], r + P[:, k]))) / (norms[k] * self.sigma) if norms[k] > 0
                      else 0.0 for k in range(P.shape[1])])
        return z, np.sqrt(2.0) * norms / self.sigma

    def bootstrap(self) -> tuple:
        """(survival of each feature's strongest peel, threshold): validate.bootstrap on the map's own data."""
        v = self.cfg["validate"]
        thetas = [f.theta for f in self.trace.fits]
        if not thetas:
            return np.zeros(0), float("nan")
        n_boot = int(v["n_bootstrap"])
        rng = np.random.default_rng([int(v["seed"]), 2])
        w = Q_(self.w_um, "um")
        p = bootstrap.survival(self.Y_t, thetas, self.top_t, self.W_t, self.sigma, n_boot, rng, w=w, cfg=self.pc, grid=self.grid)
        p0 = bootstrap.survival(self.Y_t, thetas, self.top_t, self.W_t, self.sigma, n_boot, rng, w=w, cfg=self.pc, grid=self.grid,
                                null=True)
        return np.array([p[g[0]] for g in self.groups]), float(bootstrap.threshold(p0, n_boot))

    def summary(self) -> dict:
        return {"noise_sigma_block": self.sigma_block, "noise_sigma_block_mean": self.noise["sigma_mean"],
                "noise_spikes": self.noise["n_spikes"], "sigma_stimulus": float(self.sigma), "null_rank": int(self.W_t.n_clutter_modes),
                "range_dim": self.range_dim, "n_blocks": self.n_blocks, "n_clean_off": self.n_clean_off,
                "bulk_rms_rad": self.bulk_rms_rad, "n_live_rx": int(self.live_rx.size),
                "heldout_rx": [int(self.live_rx[i]) for i in self.held], "n_peeled": int(self.trace.ell),
                "stop_reason": self.trace.stop_reason}


def analyse_mount(recording: MatrixRecording, calibration: tuple, cfg: dict) -> dict:
    """One mapping mount: the map on the training receive channels, each feature with its held-out
    and bootstrap verdicts (the remount verdict needs the other mounts: None here)."""
    m = Mount(recording, calibration, cfg, hold_out=True)
    z, z_exp = m.heldout_z()
    surv, thr = m.bootstrap()
    z_pass = heldout.z_threshold(float(cfg["validate"]["heldout_alpha"]))
    feats = []
    for k, f in enumerate(m.features):
        feats.append({**f, "heldout": bool(z[k] > z_pass), "heldout_z": float(z[k]), "heldout_z_expected": float(z_exp[k]),
                      "bootstrap": bool(surv[k] >= thr), "bootstrap_survival": float(surv[k]),
                      "remount": None, "remounts_found": None, "validated": False})
    return {**m.summary(), "bootstrap_threshold": thr, "features": feats}


def _remount(m0: list, rec: MatrixRecording, gains: tuple, cfg: dict) -> dict:
    """A remount mapped on all its live channels and registered to mount 0's features ``m0``."""
    v, w_um = cfg["validate"], float(cfg["analysis"]["w_um"])
    m = Mount(rec, gains, cfg, hold_out=False)
    tol = float(v["remount_match_w"]) * w_um
    xs = np.array([f["x_um"] for f in m.features])
    x0 = np.array([f["x_um"] for f in m0])
    s0 = np.array([max(f["sigma_fit_um"], 1e-3) for f in m0])
    d = 0.0
    if x0.size and xs.size:                 # register's matching tolerance is its w / 10: hand it 10 x tol
        d = float(register(Q_(x0, "um"), Q_(xs, "um"), Q_(10.0 * tol, "um"), Q_(2.0 * float(v["pose_shift_um"]) + tol, "um"),
                           std_a=Q_(s0, "um")).to("um").magnitude)
    found = (np.min(np.abs((xs - d)[None, :] - x0[:, None]), axis=1) <= tol) if (x0.size and xs.size) else np.zeros(x0.size, bool)
    return {**m.summary(), "registration_um": d, "found": [bool(b) for b in found],
            "features": [{k: f[k] for k in ("x_um", "sigma_um", "sigma_fit_um", "strength", "evidence_db", "n_peels")}
                         for f in m.features]}


def analyse_scenario(folder, cfg: dict, timing: dict | None = None) -> dict:
    """A scenario folder: mount0.npz with calibration_mount0.json for the map, mount1-3 for the
    remount test. ``timing``, when given, receives the seconds each mount took (kept out of the
    answer, which is the same on every run)."""
    folder = Path(folder)
    clock = time.perf_counter()
    rec0 = MatrixRecording.load(folder / "mount0.npz")
    m0 = analyse_mount(rec0, load_calibration(folder / "calibration_mount0.json"), cfg)
    del rec0
    if timing is not None:
        timing["mount0_s"] = time.perf_counter() - clock
    remounts = []
    for k in range(1, 100):
        path = folder / f"mount{k}.npz"
        if not path.exists():
            break
        clock = time.perf_counter()
        remounts.append({"mount": k, **_remount(m0["features"], MatrixRecording.load(path),
                                                load_calibration(folder / f"calibration_mount{k}.json"), cfg)})
        if timing is not None:
            timing[f"mount{k}_s"] = time.perf_counter() - clock
    need = len(remounts) // 2 + 1
    feats = []
    for i, f in enumerate(m0["features"]):
        n_found = int(sum(r["found"][i] for r in remounts))
        ok = bool(n_found >= need) if remounts else None
        feats.append({**f, "remount": ok, "remounts_found": n_found if remounts else None,
                      "validated": bool(f["heldout"] and f["bootstrap"] and ok)})
    mounts = [{"mount": 0, **{k: v for k, v in m0.items() if k != "features"}, "registration_um": 0.0}] + remounts
    return {"scenario": folder.name, "noise_sigma_block": m0["noise_sigma_block"], "noise_convention": NOISE_CONVENTION,
            "null_rank": m0["null_rank"], "n_clean_off": m0["n_clean_off"], "n_remounts": len(remounts),
            "features": feats, "mounts": mounts}


def analyse_set(path, cfg: dict, timing: dict | None = None, *, keep_going: bool = False) -> dict:
    """Every scenario under ``path`` (or ``path`` itself): the answers file's ``scenarios``. With
    ``keep_going`` a scenario that raises is answered by its error and the others still run."""
    out = {}
    for folder in scenario_folders(path):
        t = {} if timing is not None else None
        try:
            out[folder.name] = analyse_scenario(folder, cfg, t)
        except Exception as e:                                       # noqa: BLE001 -- a crash is the answer
            if not keep_going:
                raise
            out[folder.name] = {"scenario": folder.name, "error": f"{type(e).__name__}: {e}", "features": [],
                                "noise_sigma_block": None}
        if timing is not None:
            timing[folder.name] = t
    return out


def answers(scenarios: dict, cfg: dict) -> dict:
    return {"format": ANSWERS_FORMAT, "asterism": asterism.__version__, "config_hash": config_hash(cfg),
            "noise_convention": NOISE_CONVENTION, "scenarios": scenarios}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="a scenario folder (mount0.npz ...) or a folder of them")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = resolve_config(a.config)
    timing: dict = {}
    result = answers(analyse_set(a.folder, cfg, timing), cfg)
    Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
    for name, t in timing.items():
        print(f"{name}: " + ", ".join(f"{k} {v:.1f} s" for k, v in t.items()), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
