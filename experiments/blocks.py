"""E2's block model: N acquisition blocks, drift, a pulsatile clutter term, pilot pairs.

Every block sees the same static matrix Y_s = S + Y_c (signal plus stationary
clutter through the undrifted screen) modulated by a slowly drifting per-
element gain error, plus an optional harmonic clutter term and fresh noise:

    Y_b = diag(1 + d_tx,b) Y_s diag(1 + d_rx,b) + Y_h cos(2 pi f t_b + phi) [+ pilot_b] + n_b

d_b is AR(1) across blocks (rms ``skull.drift_rms``, coherence ``skull.drift_time_s``).
Nothing is bundled or sub-sampled: a block mean over any index set is the
static matrix times the mean screen factor F = mean_b (1 + d_tx)(1 + d_rx)^T,
which is one (M, n) @ (n, Q) product, and the harmonic term is a scalar mean
of cosines. The pilot pair difference (on-block minus the following block)
is the same closed form with F_on - F_partner. Noise is added by the caller
from the block variance and the count (sigma^2 / N_off; 2 sigma^2 / n_on).

The pilot visits this patch at rate / n_patches (the aggregate push budget is
split over the isoplanatic patches, C.2). ``jitter`` shifts each visit by a
uniform fraction of the spacing so the train is not commensurate with a
cardiac harmonic -- the differencing pitfall E2 measures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter


@dataclass
class PairModel:
    n_blocks: int
    block_s: float
    times_s: np.ndarray             # (N,) block centre times
    on_blocks: np.ndarray           # (n_on,) pilot-on block indices; partner = index + 1
    delta_tx: np.ndarray | None     # (N, M) complex drift, None when drift_rms == 0
    delta_rx: np.ndarray | None     # (N, Q)
    harmonic_hz: float | None = None
    harmonic_phase: float = 0.0

    @property
    def partners(self) -> np.ndarray:
        return self.on_blocks + 1

    @property
    def off_blocks(self) -> np.ndarray:
        used = np.zeros(self.n_blocks, dtype=bool)
        used[self.on_blocks] = True
        used[self.partners] = True          # partners are reserved for the differencing
        return np.flatnonzero(~used)

    @property
    def n_on(self) -> int:
        return int(self.on_blocks.size)

    def screen_factor(self, blocks: np.ndarray, M: int, Q: int) -> np.ndarray:
        """F = mean over ``blocks`` of (1 + d_tx)(1 + d_rx)^T; ones without drift."""
        if self.delta_tx is None or blocks.size == 0:
            return np.ones((M, Q), dtype=complex)
        dt, dr = self.delta_tx[blocks], self.delta_rx[blocks]
        n = blocks.size
        return (1.0 + dt.mean(axis=0)[:, None] + dr.mean(axis=0)[None, :] + (dt.T @ dr) / n)

    def harmonic_mean(self, blocks: np.ndarray) -> float:
        if self.harmonic_hz is None or blocks.size == 0:
            return 0.0
        return float(np.mean(np.cos(2 * np.pi * self.harmonic_hz * self.times_s[blocks] + self.harmonic_phase)))

    def aggregate(self, Y_static: np.ndarray, Y_h: np.ndarray | None = None) -> np.ndarray:
        """Block mean over the pilot-free blocks, before noise."""
        off = self.off_blocks
        M, Q = Y_static.shape
        out = Y_static * self.screen_factor(off, M, Q)
        if Y_h is not None:
            out = out + Y_h * self.harmonic_mean(off)
        return out

    def pilot_difference(self, K_pilot: np.ndarray, Y_static: np.ndarray, Y_h: np.ndarray | None = None) -> np.ndarray:
        """Mean over visits of (on-block - partner block), before noise: the pilot through the
        mean on-block screen, plus what drift and the harmonic leave between adjacent blocks."""
        on, pt = self.on_blocks, self.partners
        M, Q = Y_static.shape
        if on.size == 0:
            raise ValueError("no pilot visits in this integration")
        F_on, F_pt = self.screen_factor(on, M, Q), self.screen_factor(pt, M, Q)
        out = K_pilot * F_on + Y_static * (F_on - F_pt)
        if Y_h is not None:
            out = out + Y_h * (self.harmonic_mean(on) - self.harmonic_mean(pt))
        return out


def pilot_visits(n_blocks: int, block_s: float, rate_per_s: float, n_patches: int, jitter: float,
                 rng: np.random.Generator) -> np.ndarray:
    """Block indices of this patch's pilot pushes: rate / n_patches per second, each visit
    displaced by uniform(-jitter, jitter) of the spacing; partners (index + 1) stay in range
    and no two visits collide."""
    spacing_blocks = n_patches / (rate_per_s * block_s)
    n_visits = int(np.floor(n_blocks * block_s * rate_per_s / n_patches))
    if n_visits == 0:
        return np.zeros(0, dtype=int)
    centres = (np.arange(n_visits) + 0.5) * spacing_blocks
    if jitter > 0:
        centres = centres + rng.uniform(-jitter, jitter, size=n_visits) * spacing_blocks
    idx = np.unique(np.clip(np.round(centres).astype(int), 0, n_blocks - 2))
    keep = np.ones(idx.size, dtype=bool)
    keep[1:] = np.diff(idx) > 1
    return idx[keep]


def sample_drift(n_blocks: int, n_tx: int, n_rx: int, rms: float, tau_s: float, block_s: float,
                 rng: np.random.Generator) -> tuple:
    """AR(1) complex gain errors (N, M), (N, Q) with stationary rms ``rms`` and
    block-to-block correlation exp(-block_s / tau_s)."""
    if rms <= 0:
        return None, None
    rho = float(np.exp(-block_s / tau_s)) if tau_s > 0 else 0.0

    def draw(n):
        inn = (rng.normal(size=(n_blocks, n)) + 1j * rng.normal(size=(n_blocks, n))) / np.sqrt(2.0)
        x0 = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2.0)
        zi = (rho * x0)[None, :]
        out, _ = lfilter([np.sqrt(1.0 - rho**2)], [1.0, -rho], inn, axis=0, zi=zi)
        return rms * out

    return draw(n_tx), draw(n_rx)


def build_pair_model(cfg: dict, M: int, Q: int, rng: np.random.Generator) -> PairModel:
    """Draw order: pilot visits -> drift -> harmonic phase (all from ``rng``)."""
    block_s = float(cfg["noise"].get("block_ms", 20.0)) / 1000.0
    n_blocks = int(np.floor(float(cfg["noise"]["integration_s"]) / block_s))
    if n_blocks < 2:
        raise ValueError("E2 needs at least two blocks")
    arfi = cfg["calibration"]["arfi"]
    on = pilot_visits(n_blocks, block_s, float(arfi["rate_per_s"]), int(cfg["isoplanatic"]["n_patches"]),
                      float(arfi.get("jitter", 0.0)), rng)
    sk = cfg["skull"]
    d_tx, d_rx = sample_drift(n_blocks, M, Q, float(sk.get("drift_rms", 0.0)), float(sk.get("drift_time_s", 10.0)),
                              block_s, rng)
    f_h = cfg["clutter"].get("harmonic_hz")
    phase = float(rng.uniform(0, 2 * np.pi)) if f_h is not None else 0.0
    return PairModel(n_blocks, block_s, (np.arange(n_blocks) + 0.5) * block_s, on, d_tx, d_rx,
                     None if f_h is None else float(f_h), phase)
