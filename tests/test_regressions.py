"""Regressions caught by the first full E3/E4 sweep (version 0.0.3)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from asterism.estimator import detect
from asterism.estimator.peel import peel
from asterism.forward.primitives import Boundary, Centroid
from asterism.metrics.discovery import db_per_octave
from asterism.units import Q_
from helpers import W_UM, assemble, make_operator, make_whitener

ROOT = Path(__file__).resolve().parents[1]


def test_db_per_octave_rejects_a_positional_false_for_p():
    """db_per_octave(0.5, False) silently set p = 0 and printed 0.00 dB in a claim note."""
    with pytest.raises(ValueError, match="keyword"):
        db_per_octave(0.5, False)
    assert db_per_octave(0.5, conditioning_term=False) == pytest.approx(6.02, abs=0.01)


def test_edge_templates_on_the_grid_are_valid_but_an_edge_outside_the_roi_is_degenerate():
    """On-grid edge templates keep their transition inside the ROI and survive the null
    (~1e-2 of their energy at the boundary nodes). The 0.0.2 failure came from the Newton
    polish walking an edge PAST the ROI boundary, where the profile is the constant (k = 0)
    mode and ~1e-15 survives: the fitter now stays inside its bracket and reports such a
    solution as degenerate instead of fitting an amplitude of 1e12."""
    from asterism.estimator.detect import Candidate
    from asterism.estimator.fit import profile_likelihood
    op = make_operator(64)
    W = make_whitener(op)
    Y, sigma, _, _ = assemble(op, W, [Centroid(Q_(1234.5, "um"), 12.0, 0)], 48.3, np.random.default_rng(1))
    entry = detect._kind_entry(op, W, "boundary", Q_(50.0, "um"))
    assert entry["valid"].all()
    r = W.apply(Y)
    outside = Candidate(Q_(-31000.0, "um"), 1.0, "boundary", Q_(50.0, "um"), True, -1)
    f = profile_likelihood(r, outside, op, W, sigma)
    assert f.degenerate and not f.converged
    # a legitimate edge candidate at the boundary node is fitted, not flagged
    edge_node = Candidate(Q_(op.grid[5], "um"), 1.0, "boundary", Q_(50.0, "um"), True, 5)
    g = profile_likelihood(r, edge_node, op, W, sigma)
    assert not g.degenerate and abs(g.theta.x0.magnitude - op.grid[5]) <= 2 * op.dx


def test_cross_kind_peaks_of_one_source_are_not_rivals():
    """A point source shows up in the centroid, blob and boundary maps at offsets within 3w;
    the centroid peak must still be reported isolated."""
    op = make_operator(64)
    W = make_whitener(op)
    Y, sigma, _, _ = assemble(op, W, [Centroid(Q_(1234.5, "um"), 12.0, 0)], 48.3, np.random.default_rng(1))
    grid = Q_(op.grid, "um")
    r = W.apply(Y)
    kinds = ("centroid", "boundary", "blob")
    widths = {"boundary": Q_(50.0, "um"), "blob": Q_(300.0, "um")}
    ev = {k: detect.evidence_map(r, op, W, grid, sigma, k, widths.get(k)) for k in kinds}
    c = detect.strongest_isolated(ev, grid, W_UM, kinds)
    assert c.isolated and c.kind == "centroid" and abs(c.x.magnitude - 1234.5) < op.dx


def test_the_failing_e4_seed_now_completes():
    """E4 cell gamma 0.4 / 48.3 dB, seed 1001, version 0.0.2: the peel fell through to a
    degenerate edge template and poisoned the nulled space. Now it stops cleanly."""
    sys.path.insert(0, str(ROOT))
    from experiments.forward_data import assemble as assemble_cfg
    from experiments.ladder import peel_config
    from experiments.registry import resolve_config
    cfg = resolve_config(ROOT / "configs" / "experiments" / "E4_gamma_sensitivity.yaml")
    cfg.pop("sweep")
    cfg["scene"]["gamma"] = 0.4
    cfg["noise"]["rho_agg_db"] = 48.3
    fd = assemble_cfg(cfg, 1001)
    tr = peel(fd.Y, fd.op_est, fd.whitener, fd.grid, fd.sigma, fd.w, peel_config(cfg))
    assert tr.ell >= 3
    assert all(not f.degenerate for f in tr.fits)
    assert tr.stop_reason.split(":")[0] in {"gate", "residue", "not isolated", "degenerate template"}
