"""Properties that must hold for every input, with the inputs drawn by hypothesis instead of
picked by hand.

Four families, each a statement the rest of the harness leans on without restating it:

* the clutter projector is a projector -- idempotent, Hermitian, zero on every k <= k_c mode
  pushed through the operator it was built from -- for any aperture, not only the 128-element
  layout the other tests use (detect.py relies on <Pi S, r> = <S, r>, invariant 3 on the null);
* the profile-likelihood fit is homogeneous in the data: c r gives c A_hat at the same position
  (the amplitude is profiled out linearly and the search objective scales by |c|**2), so a
  change of units or a calibration constant cannot move a feature;
* the config hash sees hashed values and nothing else: not key order, not a top-level
  bookkeeping key (leading underscore), not run.n_workers (invariants 9 and 10);
* an interval brackets its estimate wherever the package returns a resampled interval.

The examples are derived from each test function itself (``derandomize``: the same ones on
every run until the test or hypothesis changes) and nothing is read from or written to
hypothesis's example database, so a run is reproducible (invariant 9). The tolerances below
were fixed before the first run.
"""

import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from asterism.estimator import detect, fit
from asterism.forward.clutter import band_modes
from asterism.forward.primitives import Blob, Boundary, Centroid, amplitude, position
from asterism.metrics.discovery import discovery_curve
from asterism.metrics.invariants import phase_dilution_db
from asterism.units import Q_
from experiments.compare import compare
from experiments.registry import config_hash
from helpers import KC, assemble, make_operator, make_whitener

PROPERTY = settings(deadline=None, derandomize=True, database=None)

PROJECTOR_TOL = 1e-12            # relative: round-off of an orthonormal basis (test_projection_consistency and
                                 # test_clutter hold the 16 x 16 and 64 x 64 cases to the same level)
POSITION_TOL_UM = fit.XATOL_UM   # 1e-4 um, the fit's own search tolerance: far below any CRB the harness meets
AMPLITUDE_RTOL = 1e-5            # an amplitude turns by at most 2 k = 1.6e-2 rad per um of position (two-way
                                 # phase at 2 MHz), so 1e-4 um allows 1.6e-6
ROUNDOFF = 1e-9                  # relative slack on an interval end


# ---- the clutter projector ---------------------------------------------------------------------

def projector_errors(n: int, layout_seed: int, data_seed: int, gains: bool) -> tuple:
    """(idempotence, asymmetry, worst surviving clutter mode) of the whitener of a random
    ``n``-element aperture, each relative to the norm of what went in."""
    op = make_operator(n, seed=layout_seed, gains=gains)
    W = make_whitener(op)
    rng = np.random.default_rng(data_seed)
    A, B = (rng.normal(size=op.shape) + 1j * rng.normal(size=op.shape) for _ in range(2))
    PA, PB = W.apply(A), W.apply(B)
    idempotence = np.linalg.norm(W.apply(PA) - PA) / np.linalg.norm(A)
    asymmetry = abs(np.vdot(PA, B) - np.vdot(A, PB)) / (np.linalg.norm(A) * np.linalg.norm(B))
    responses = [op.response(mode) for mode in band_modes(Q_(op.grid, "um"), KC)]
    survives = max(np.linalg.norm(W.apply_model(K)) / np.linalg.norm(K) for K in responses)
    return float(idempotence), float(asymmetry), float(survives)


@settings(PROPERTY, max_examples=30)
@given(n=st.integers(16, 48), layout_seed=st.integers(0, 10_000), data_seed=st.integers(0, 10_000), gains=st.booleans())
def test_the_clutter_projector_is_idempotent_hermitian_and_annihilates_every_clutter_mode(n, layout_seed, data_seed, gains):
    """Pi Pi A = Pi A and <Pi A, B> = <A, Pi B> for random A, B, and Pi K_j = 0 for the response
    K_j of each of the 21 band modes, with and without a screen on the elements."""
    idempotence, asymmetry, survives = projector_errors(n, layout_seed, data_seed, gains)
    assert idempotence < PROJECTOR_TOL
    assert asymmetry < PROJECTOR_TOL
    assert survives < PROJECTOR_TOL


# ---- the fit is homogeneous in the data ----------------------------------------------------------

WIDTH_UM = {"centroid": None, "blob": 300.0, "boundary": 50.0}        # the scene defaults (configs/base.yaml)
FIT_CASES = [("centroid", "none"), ("blob", "none"), ("blob", "subspace"), ("boundary", "none"), ("boundary", "subspace")]


def scaled_fit_errors(n: int, seed: int, case: tuple, x_um: float, rho_db: float, scale: complex) -> tuple:
    """Fit one primitive of ``case`` = (kind, width mode) in noise at ``rho_db``, then the same
    data times ``scale``: (position shift in um, relative error of the amplitude against
    scale * the first amplitude, whether either fit was refused as degenerate)."""
    kind, mode = case
    op = make_operator(n, seed=seed)
    W = make_whitener(op)
    width = None if kind == "centroid" else Q_(WIDTH_UM[kind], "um")
    x, A = Q_(x_um, "um"), 12.0 * np.exp(0.7j)
    if kind == "centroid":
        theta = Centroid(x, A, 0)
    else:
        theta = Blob(x, width, A, 0) if kind == "blob" else Boundary(x, width, A, 0j, 0)
    Y, sigma, _, _ = assemble(op, W, [theta], rho_db, np.random.default_rng(seed + 2))
    r = W.apply(Y)
    j = int(np.argmin(np.abs(op.grid - x_um)))
    cand = detect.Candidate(Q_(op.grid[j], "um"), 1.0, kind, width, True, j)
    f = fit.profile_likelihood(r, cand, op, W, sigma, width_nuisance=mode)
    g = fit.profile_likelihood(scale * r, cand, op, W, abs(scale) * sigma, width_nuisance=mode)
    shift = abs(float(position(g.theta).to("um").magnitude) - float(position(f.theta).to("um").magnitude))
    expected = scale * amplitude(f.theta)
    return shift, float(abs(amplitude(g.theta) - expected) / abs(expected)), bool(f.degenerate or g.degenerate)


# |c| in [1e-3, 0.5] or [2, 1e3] and a phase at least 0.1 rad from zero: never the identity
SCALES = st.builds(lambda decades, phase: 10.0 ** decades * np.exp(1j * phase),
                   st.one_of(st.floats(-3.0, -0.3), st.floats(0.3, 3.0)), st.floats(0.1, 2 * np.pi - 0.1))


@pytest.mark.parametrize("case", FIT_CASES, ids="-".join)
@settings(PROPERTY, max_examples=10)
@given(n=st.integers(16, 48), seed=st.integers(0, 10_000), x_um=st.floats(-15_000.0, 15_000.0),
       rho_db=st.floats(30.0, 72.0), scale=SCALES)
def test_scaling_the_data_scales_the_fitted_amplitude_and_leaves_the_position(case, n, seed, x_um, rho_db, scale):
    """profile_likelihood(c r) returns c A_hat at the position profile_likelihood(r) returns, for
    every kind and both width treatments, c spanning six decades of modulus and any phase."""
    shift, amplitude_error, degenerate = scaled_fit_errors(n, seed, case, x_um, rho_db, scale)
    assert not degenerate                       # the property is empty for a template the fit refuses
    assert shift <= POSITION_TOL_UM
    assert amplitude_error <= AMPLITUDE_RTOL


# ---- the config hash -----------------------------------------------------------------------------

KEYS = st.text(alphabet="abcdefgh", min_size=1, max_size=3)           # never "run", never a leading underscore
SCALARS = st.one_of(st.none(), st.booleans(), st.integers(-10**6, 10**6),
                    st.floats(allow_nan=False, allow_infinity=False), st.text(max_size=6))
LEAVES = st.one_of(SCALARS, st.lists(SCALARS, max_size=3))            # what a YAML value can be
SECTIONS = st.recursive(LEAVES, lambda inner: st.dictionaries(KEYS, inner, max_size=3), max_leaves=8)
RUN = st.fixed_dictionaries({"seeds": st.integers(0, 40), "seed_base": st.integers(0, 5000)},
                            optional={"n_workers": st.integers(1, 64), "save_raw_matrices": st.booleans()})


@st.composite
def configs(draw) -> dict:
    """A resolved config in miniature: nested sections of YAML values and a ``run`` block."""
    cfg = draw(st.dictionaries(KEYS, SECTIONS, max_size=4))
    cfg["run"] = draw(RUN)
    return cfg


def reordered(obj, rnd):
    """The same mapping with the keys of every nested dict in another order. A list is a value:
    its order is part of it."""
    if not isinstance(obj, dict):
        return obj
    keys = list(obj)
    rnd.shuffle(keys)
    return {k: reordered(obj[k], rnd) for k in keys}


def hashed_leaves(obj: dict, prefix: tuple = ()) -> list:
    """Paths of the values the hash is meant to see: every leaf except run.n_workers."""
    out = []
    for k, v in obj.items():
        path = prefix + (k,)
        if isinstance(v, dict) and v:
            out.extend(hashed_leaves(v, path))
        elif path != ("run", "n_workers"):
            out.append(path)
    return out


@settings(PROPERTY, max_examples=100)
@given(cfg=configs(), rnd=st.randoms(use_true_random=False))
def test_the_config_hash_does_not_depend_on_key_order(cfg, rnd):
    assert config_hash(reordered(cfg, rnd)) == config_hash(cfg)


@settings(PROPERTY, max_examples=100)
@given(cfg=configs(), bookkeeping=st.dictionaries(st.text(alphabet="abcdefgh_", max_size=6).map(lambda s: "_" + s), SECTIONS, min_size=1, max_size=3),
       workers=st.one_of(st.none(), st.integers(1, 256)))
def test_the_config_hash_ignores_bookkeeping_keys_and_the_worker_count(cfg, bookkeeping, workers):
    """Top-level keys with a leading underscore (_source, _cell, _workers) and run.n_workers are
    not part of a result: present, absent or changed, the hash is the same."""
    base = config_hash(cfg)
    assert config_hash({**cfg, **bookkeeping}) == base
    run = {k: v for k, v in cfg["run"].items() if k != "n_workers"}
    if workers is not None:
        run["n_workers"] = workers
    assert config_hash({**cfg, "run": run}) == base
    assert config_hash({**cfg, **bookkeeping, "run": run}) == base


def another_value(old):
    """Strategy for a YAML value that is not ``old``: of the same type where the type has one
    (48.3 for 48.4, refit for greedy, [2, 1] for [1, 2]: the order of a list is part of it), or
    of any type (1, 1.0 and true are three values)."""
    def differs(v):
        return repr(v) != repr(old)

    same_type = {bool: st.booleans(), int: st.integers(-10**6, 10**6), str: st.text(max_size=6),
                 float: st.floats(allow_nan=False, allow_infinity=False), list: st.lists(SCALARS, max_size=3)}.get(type(old))
    options = [LEAVES.filter(differs)]
    if same_type is not None:
        options.append(same_type.filter(differs))
    if isinstance(old, list) and differs(old[::-1]):
        options.append(st.just(old[::-1]))
    return st.one_of(options[::-1])


@settings(PROPERTY, max_examples=300)
@given(cfg=configs(), data=st.data())
def test_the_config_hash_changes_with_any_other_value(cfg, data):
    """One hashed leaf replaced by a different value, or one key added, is a different run."""
    base = config_hash(cfg)
    path = data.draw(st.sampled_from(sorted(hashed_leaves(cfg))))
    parent = changed = copy.deepcopy(cfg)
    for k in path[:-1]:
        parent = parent[k]
    old = parent[path[-1]]
    if path in (("run", "seeds"), ("run", "seed_base")):          # these two must stay integers: they are the seed list
        new = data.draw(st.integers(0, 5000).filter(lambda v: v != old))
    else:
        new = data.draw(another_value(old))
    parent[path[-1]] = new
    assert config_hash(changed) != base
    key = data.draw(KEYS.filter(lambda k: k not in cfg))
    assert config_hash({**cfg, key: data.draw(LEAVES)}) != base


# ---- intervals bracket their estimates -----------------------------------------------------------

def brackets(lo: float, estimate: float, hi: float) -> bool:
    """lo <= estimate <= hi up to round-off. An estimate that is nan (the rate is inconclusive
    below three crossings, a level never crosses 50 %) asks only that an interval, where the
    resamples gave one, is not inverted."""
    if not np.isfinite(estimate):
        return bool((np.isnan(lo) and np.isnan(hi)) or lo <= hi)
    slack = ROUNDOFF * max(1.0, abs(estimate))
    return bool(np.isfinite(lo) and np.isfinite(hi) and lo - slack <= estimate <= hi + slack)


def discovery_intervals(ell: np.ndarray, rho: np.ndarray, n_levels: int) -> list:
    """[(name, lo, estimate, hi)] for every interval discovery_curve returns."""
    out = discovery_curve(ell, rho, n_levels=n_levels)
    rows = [(name, out[f"{name}_ci95"][0], out[name], out[f"{name}_ci95"][1])
            for name in ("db_per_level", "db_per_level_secondary")]
    rows += [(f"rho50 of level {lv}", ci[0], r50, ci[1])
             for lv, r50, ci in zip(out["levels"], out["rho50_db"], out["rho50_ci95"])]
    return rows


@st.composite
def ladders(draw) -> tuple:
    """(ell, rho, n_levels): realised depths (n_rho, n_seeds) of an ``n_levels`` ladder. Each
    seed discovers level l once rho passes that seed's threshold for l and for every level
    above it, as in a peel -- thresholds are drawn freely, so a seed may never get anywhere."""
    n_levels, n_rho, n_seeds = draw(st.integers(1, 6)), draw(st.integers(3, 8)), draw(st.integers(2, 12))
    rho = np.array(sorted(draw(st.lists(st.integers(0, 96), min_size=n_rho, max_size=n_rho, unique=True))), dtype=float)
    thresholds = np.array(draw(st.lists(st.lists(st.integers(-6, 102), min_size=n_levels, max_size=n_levels),
                                        min_size=n_seeds, max_size=n_seeds)), dtype=float)
    ell = (rho[:, None, None] >= thresholds[None, :, :]).cumprod(axis=2).sum(axis=2)
    return ell.astype(float), rho, n_levels


@settings(PROPERTY, max_examples=40)
@given(ladder=ladders())
def test_discovery_intervals_bracket_their_estimates(ladder):
    """rho50 per level, the dB per level and its secondary estimate each lie inside their own
    seed-bootstrap interval (discovery_curve, 2000 resamples). Stated for ladders: on a table of
    depths with no trend in rho the estimates are noise and can fall outside (the secondary rate
    is then one over a slope near zero)."""
    ell, rho, n_levels = ladder
    for name, lo, estimate, hi in discovery_intervals(ell, rho, n_levels):
        assert brackets(lo, estimate, hi), f"{name}: {lo} <= {estimate} <= {hi} fails"


def scorecard_run(root: Path, records_by_case: dict) -> Path:
    """A scorecard results directory holding just what compare.load reads."""
    for i, (case, records) in enumerate(records_by_case.items()):
        d = root / "cells" / f"{i:02d}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"cell": {"scorecard.case": case}, "records": records}), encoding="utf-8")
    return root


def scorecard_record(seed: int, ell: int, n_false: int) -> dict:
    """One seed's record with ``ell`` peels on a truth and ``n_false`` peels a full w from any."""
    return {"seed": seed, "ell_realised": ell, "n_peeled": ell + n_false, "w_um": 1000.0,
            "position_error_um": [0.0] * ell + [1000.0] * n_false, "truth_x_um": [], "peel_x_um": [], "truth_kind": []}


SEED_OUTCOMES = st.tuples(st.integers(0, 12), st.integers(0, 6))                # (depth, false features) of one seed


@settings(PROPERTY, max_examples=40)
@given(cases=st.lists(st.integers(2, 16).flatmap(lambda n: st.tuples(st.lists(SEED_OUTCOMES, min_size=n, max_size=n),
                                                                     st.lists(SEED_OUTCOMES, min_size=n, max_size=n))),
                      min_size=1, max_size=3))
def test_scorecard_comparison_intervals_bracket_their_differences(cases):
    """compare(): the paired change in depth and in false features per seed each lie inside
    their own interval, for any two runs sharing at least two seeds."""
    with tempfile.TemporaryDirectory() as tmp:
        runs = [scorecard_run(Path(tmp) / name, {f"case{i}": [scorecard_record(s, *outcome) for s, outcome in enumerate(pair[k])]
                                                 for i, pair in enumerate(cases)})
                for k, name in enumerate(("a", "b"))]
        rows = compare(*runs)
    assert len(rows) == len(cases)
    for row in rows:
        assert brackets(row["d_ell_ci95"][0], row["d_ell"], row["d_ell_ci95"][1]), row
        assert brackets(row["d_false_ci95"][0], row["d_false"], row["d_false_ci95"][1]), row
        assert np.isfinite(row["d_ell"]) and np.isfinite(row["d_false"])


@settings(PROPERTY, max_examples=40)
@given(shape=st.tuples(st.integers(2, 12), st.integers(2, 12)), seed=st.integers(0, 10_000),
       sigma_deg=st.floats(0.1, 20.0), n_draws=st.integers(8, 400))
def test_the_phase_dilution_interval_brackets_its_estimate(shape, seed, sigma_deg, n_draws):
    """phase_dilution_db: lower < dilution < upper for any matrix and phase error, from 8 draws
    up (with fewer, 1.96 sqrt(2 / n) >= 1 and the chi-square spread has no upper end)."""
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    dilution, (lo, hi) = phase_dilution_db(Y, np.deg2rad(sigma_deg), n_draws, rng)
    assert np.isfinite(dilution) and lo < dilution < hi
