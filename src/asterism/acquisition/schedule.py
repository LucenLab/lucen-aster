"""When things happen in a stimulus-locked acquisition: the stimulus, and the body's own rhythms.

An acquisition is a sequence of blocks (one full-matrix frame each, 20 ms at the operating
point). The stimulus is switched on and off in epochs; the tissue follows with a first-order
lag; heart and breathing move the tissue all the while, and the clutter drifts. Whether those
average away depends on timing alone: a rhythm that keeps step with the stimulus epochs does
not (E2_harmonic showed it for the calibration pilot), which is why the off time is jittered.

Everything here is a time course over blocks, drawn from a seeded generator. The matrices they
multiply are built elsewhere (tissue.frames).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Schedule:
    t_s: np.ndarray            # (N,) block centre times
    block_s: float
    commanded: np.ndarray      # (N,) 1.0 while the stimulus is commanded on, else 0.0
    response: np.ndarray       # (N,) in [0, 1]: the tissue's response, the command through a first-order lag
    clean_off: np.ndarray      # (N,) bool: off, and the response has decayed for at least ``settle`` lags

    @property
    def n_blocks(self) -> int:
        return int(self.t_s.size)


def stimulus(n_blocks: int, block_s: float, rng: np.random.Generator, *, on_s: float, off_s: float,
             jitter_s: float = 0.0, tau_s: float = 0.05, settle: float = 5.0) -> Schedule:
    """Epochs of ``on_s`` on and ``off_s`` + U(0, ``jitter_s``) off, starting off. ``tau_s`` is the
    lag of the tissue's response; a block is ``clean_off`` when the stimulus has been off for at
    least ``settle`` lags (where a null may be learned without learning the response)."""
    if not (on_s > 0 and off_s > 0 and jitter_s >= 0 and tau_s > 0 and block_s > 0):
        raise ValueError("on_s, off_s, tau_s, block_s must be positive and jitter_s non-negative")
    t = (np.arange(int(n_blocks)) + 0.5) * float(block_s)
    commanded = np.zeros(t.size)
    since_off = np.full(t.size, np.inf)
    clock, total = 0.0, t[-1] + block_s
    last_off = 0.0
    while clock < total:
        off = off_s + (float(rng.uniform(0.0, jitter_s)) if jitter_s > 0 else 0.0)
        start = clock + off
        stop = start + on_s
        commanded[(t >= start) & (t < stop)] = 1.0
        idle = (t >= last_off) & (t < start)
        since_off[idle] = t[idle] - last_off
        last_off, clock = stop, stop
    tail = t >= last_off
    since_off[tail] = t[tail] - last_off
    a = float(-np.expm1(-block_s / tau_s))
    response = np.empty(t.size)
    r = 0.0
    for b in range(t.size):
        r = r + (commanded[b] - r) * a
        response[b] = r
    clean = (commanded == 0.0) & (since_off >= settle * tau_s)
    return Schedule(t_s=t, block_s=float(block_s), commanded=commanded, response=response, clean_off=clean)


def wander(n: int, dt_s: float, coherence_s: float, rng: np.random.Generator) -> np.ndarray:
    """(n,) a unit-variance AR(1) course with the given coherence time (rate wander, slow drift)."""
    rho = float(np.exp(-dt_s / coherence_s))
    x = np.empty(int(n))
    x[0] = rng.normal()
    kicks = np.sqrt(1.0 - rho**2) * rng.normal(size=int(n))
    for i in range(1, int(n)):
        x[i] = rho * x[i - 1] + kicks[i]
    return x


def rhythm(t_s: np.ndarray, rate_hz: float, rng: np.random.Generator, *, rate_wander: float = 0.0,
           wander_coherence_s: float = 10.0, harmonics: tuple = (1.0,)) -> np.ndarray:
    """(N,) a unit-rms periodic course at ``rate_hz`` whose rate wanders by ``rate_wander``
    (relative rms) with the given coherence: the heartbeat, or breathing. ``harmonics`` are the
    relative amplitudes of the fundamental and its overtones; their phases are drawn."""
    t = np.asarray(t_s, dtype=float)
    dt = float(t[1] - t[0]) if t.size > 1 else 1.0
    rate = float(rate_hz) * (1.0 + float(rate_wander) * wander(t.size, dt, wander_coherence_s, rng)) if rate_wander > 0 \
        else np.full(t.size, float(rate_hz))
    phase = 2.0 * np.pi * (np.cumsum(rate) * dt) + float(rng.uniform(0.0, 2.0 * np.pi))
    out = np.zeros(t.size)
    for h, a in enumerate(harmonics, start=1):
        out += float(a) * np.cos(h * phase + float(rng.uniform(0.0, 2.0 * np.pi)))
    return out / np.sqrt(0.5 * float(np.sum(np.asarray(harmonics, dtype=float) ** 2)))


def held(n_blocks: int, hold: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """(size, n_blocks) unit normal draws, each kept for ``hold`` blocks and new after that:
    clutter that is the same field for ``hold`` blocks."""
    groups = int(np.ceil(int(n_blocks) / int(hold)))
    return np.repeat(rng.normal(size=(int(size), groups)), int(hold), axis=1)[:, :int(n_blocks)]
