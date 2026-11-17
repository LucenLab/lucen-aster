"""Null-calibrated bootstrap: per-feature survival probability against K=0 nulls.

Only the aggregate matrix Y exists (blocks are not simulated), so a resample is Y plus one
fresh noise draw at the measured sigma. The per-entry noise of a resample is therefore
sqrt(2) sigma, and the detection is told so: its gate stays a calibrated z-test, 3 dB harder
than the one the map passed.

A resample is not re-peeled from scratch: a mixed-kind peel at 128 elements is ~25 s, nearly
all of it the profile-likelihood position fit, and 200 resamples per map would cost more than
the map by two orders of magnitude. Each feature is instead RE-DETECTED CONDITIONALLY: the
other mapped features are subtracted (their fitted models, through the same projector), the
evidence map of the feature's own kind and width is formed on what is left, and the feature
survives the resample if the evidence within w/10 of the mapped position clears the gate
and is within 1 dB of the strongest anywhere within 3 w. (Not "the peak sits within w/10":
a 300 um blob has a flat-topped map whose maximum wanders by 200 um at 30 dB while the
evidence at the mapped position stays within 0.1 dB of it.) That is one evidence map per
feature per resample. What it
gives up is the interaction between detections: a resample in which a different peel order
would have merged or split two features is not seen here (the split guard and the remount
test cover that ground).

The null is the same procedure on data with nothing in it (two noise draws, K = 0): the
probability that a peak clears the gate within w/10 of the feature position by chance. It
sets the floor a survival probability has to clear (:func:`threshold`). A noise-added
resample does not assume the fitted model, so a ghost born of a noise fluctuation is
destroyed by it; a ghost born of deterministic model mismatch is not -- that is what the
remount test is for.
"""

from __future__ import annotations

import numpy as np

from ..estimator import detect
from ..estimator.peel import PeelConfig, peel
from ..forward.noise import sample
from ..forward.primitives import kind_of, position, width_of
from ..units import Q_, Quantity, amplitude_ratio_from_db, quantities

MIN_SURVIVAL = 0.5
WINDOW_W = detect.ISOLATION_W        # the neighbourhood a feature has to win: 3 w, as in the peel
PEAK_DB = -1.0                       # ... to within this much of its strongest point


@quantities(w="[length]")
def survival(Y: np.ndarray, thetas: list, operator, whitener, sigma: float,
             n_boot: int, rng: np.random.Generator, *, w: Quantity, cfg: PeelConfig,
             grid: Quantity | None = None, null: bool = False) -> np.ndarray:
    """(K,) probability each feature is re-found under resampling, calibrated on nulls.

    ``null=False``: resamples of ``Y``. ``null=True``: the same number of K = 0 resamples
    (noise only), giving the chance rate at each feature position for :func:`threshold`."""
    K = len(thetas)
    if not K or int(n_boot) <= 0:
        return np.zeros(K)
    grid = Q_(operator.grid, "um") if grid is None else grid
    g_um = np.asarray(operator.grid, dtype=float)
    w_um = float(w.to("um").magnitude)
    x_um = [float(position(t).to("um").magnitude) for t in thetas]
    windows = [np.abs(g_um - x) <= WINDOW_W * w_um for x in x_um]
    cores = [np.abs(g_um - x) <= w_um / 10 for x in x_um]
    top = float(amplitude_ratio_from_db(PEAK_DB))
    gate = float(amplitude_ratio_from_db(cfg.gate_z_db))
    sigma_b = float(np.sqrt(2.0) * sigma)
    Y = np.asarray(Y)
    models = [whitener.apply_model(operator.K(t)) for t in thetas]
    residual = whitener.apply(Y) - sum(models)          # what the map left behind
    hits = np.zeros(K)
    for _ in range(int(n_boot)):
        if null:
            base = whitener.apply(sample(Y.shape, sigma, rng))
        fresh = whitener.apply(sample(Y.shape, sigma, rng))
        for k, t in enumerate(thetas):
            r_k = (base if null else residual + models[k]) + fresh
            em = detect.evidence_map(r_k, operator, whitener, grid, sigma_b, kind_of(t), width_of(t))
            here = float(np.max(em.values[cores[k]])) if cores[k].any() else 0.0
            hits[k] += bool(here >= gate and here >= top * float(np.max(em.values[windows[k]])))
    return hits / int(n_boot)


def threshold(p_null: np.ndarray, n_boot: int) -> float:
    """Survival probability a feature must reach: at least one half, and above the largest
    null rate by three binomial standard errors (at most 0.5 / sqrt(n_boot) each)."""
    worst = float(np.max(p_null)) if np.size(p_null) else 0.0
    return max(MIN_SURVIVAL, worst + 3.0 * 0.5 / np.sqrt(max(int(n_boot), 1)))


@quantities(w="[length]")
def survival_repeel(Y: np.ndarray, thetas: list, operator, whitener, sigma: float,
                    n_boot: int, rng: np.random.Generator, *, w: Quantity, cfg: PeelConfig,
                    grid: Quantity | None = None) -> np.ndarray:
    """(K,) share of resamples in which a FULL re-peel finds a feature within w/10 of feature k.

    The reference :func:`survival` is checked against: the same resample (Y plus a fresh noise
    draw, the gate told sqrt(2) sigma) peeled from scratch with the map's own configuration, so
    a resample in which the peel order changes, or two features merge or split, counts. It
    costs a peel per resample where the conditional form costs an evidence map per feature;
    E7 runs it on a few seeds with a few resamples and reports how the two agree."""
    K = len(thetas)
    if not K or int(n_boot) <= 0:
        return np.zeros(K)
    grid = Q_(operator.grid, "um") if grid is None else grid
    tol = float(w.to("um").magnitude) / 10
    x_um = np.array([float(position(t).to("um").magnitude) for t in thetas])
    sigma_b = float(np.sqrt(2.0) * sigma)
    Y = np.asarray(Y)
    hits = np.zeros(K)
    for _ in range(int(n_boot)):
        tr = peel(Y + sample(Y.shape, sigma, rng), operator, whitener, grid, sigma_b, w, cfg)
        found = tr.positions().to("um").magnitude
        if found.size:
            hits += np.min(np.abs(found[None, :] - x_um[:, None]), axis=1) <= tol
    return hits / int(n_boot)
