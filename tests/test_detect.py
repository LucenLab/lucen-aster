"""Detection: rank-1 point evidence, cached denominators, isolation with nulled shoulders."""

import numpy as np
import pytest

from asterism.estimator import detect
from asterism.forward.primitives import Blob, Boundary, Centroid
from asterism.units import Q_, amplitude_ratio_from_db
from helpers import W_UM, assemble, make_operator, make_whitener

X_TRUE = 1234.5


@pytest.fixture(scope="module")
def op():
    return make_operator()


@pytest.fixture(scope="module")
def W(op):
    return make_whitener(op)


def _theta(kind):
    if kind == "centroid":
        return Centroid(Q_(X_TRUE, "um"), 12.0 * np.exp(0.7j), 0), None
    if kind == "blob":
        return Blob(Q_(X_TRUE, "um"), Q_(300.0, "um"), 12.0 * np.exp(0.7j), 0), Q_(300.0, "um")
    return Boundary(Q_(X_TRUE, "um"), Q_(50.0, "um"), 12.0 * np.exp(0.7j), 0j, 0), Q_(50.0, "um")


@pytest.mark.parametrize("kind", ["centroid", "blob", "boundary"])
def test_evidence_peaks_at_the_true_node_at_rho_agg(op, W, kind):
    """By the SNR definition the evidence at the true position is rho_agg, for every kind."""
    theta, width = _theta(kind)
    Y, sigma, _, _ = assemble(op, W, [theta], 48.3, np.random.default_rng(1))
    em = detect.evidence_map(W.apply(Y), op, W, Q_(op.grid, "um"), sigma, kind, width)
    j_true = int(np.argmin(np.abs(op.grid - X_TRUE)))
    assert abs(int(np.argmax(em.values)) - j_true) <= 1
    assert em.values[j_true] == pytest.approx(amplitude_ratio_from_db(48.3), rel=0.05)


def test_cached_denominators_match_direct_projection(op, W):
    ent = detect._kind_entry(op, W, "centroid", None)
    for j in (0, 5, 624, 1199):
        E = np.outer(op.A_tx[:, j], op.A_rx[:, j])
        assert ent["den2"][j] == pytest.approx(np.linalg.norm(W.apply_model(E)) ** 2, rel=1e-9)
    for kind, width in (("blob", Q_(300.0, "um")), ("boundary", Q_(50.0, "um"))):
        ent = detect._kind_entry(op, W, kind, width)
        for j in (7, 600, 605, 1180, 1199):               # including the ROI edges, where an
            th = (Blob(Q_(op.grid[j], "um"), width, 1.0 + 0j, 0) if kind == "blob"   # edge template
                  else Boundary(Q_(op.grid[j], "um"), width, 1.0 + 0j, 0j, 0))       # is 99.7 % nulled
            direct = np.linalg.norm(W.apply_model(op.K(th) / op.scale(th))) ** 2
            assert ent["den2"][j] == pytest.approx(direct, rel=1e-8)


def test_strongest_isolated_ignores_nulled_shoulders(op, W):
    """Nulling gives the PSF -3 dB shoulders ~1 w out; they are not rivals."""
    theta, _ = _theta("centroid")
    Y, sigma, _, _ = assemble(op, W, [theta], 48.3, np.random.default_rng(1))
    grid = Q_(op.grid, "um")
    em = detect.evidence_map(W.apply(Y), op, W, grid, sigma, "centroid")
    c = detect.strongest_isolated({"centroid": em}, grid, W_UM, ("centroid",))
    assert c.isolated and abs(c.x.magnitude - X_TRUE) < op.dx and c.kind == "centroid"


def test_strongest_isolated_flags_a_genuine_rival():
    """Two comparable peaks 2 w apart: neither is isolated; the best is returned flagged."""
    grid_um = -30000.0 + (np.arange(1200) + 0.5) * 50.0
    v = np.exp(-0.5 * ((grid_um - 0.0) / 400.0) ** 2) * 100 + np.exp(-0.5 * ((grid_um - 2200.0) / 400.0) ** 2) * 80
    em = detect.EvidenceMap(values=v, kind="centroid", width=None, grid_um=grid_um)
    c = detect.strongest_isolated({"centroid": em}, Q_(grid_um, "um"), W_UM, ("centroid",))
    assert not c.isolated and abs(c.x.magnitude) < 50.0


def test_unnulled_residual_is_refused(op, W):
    theta, _ = _theta("centroid")
    Y, sigma, _, _ = assemble(op, W, [theta], 48.3, np.random.default_rng(1))
    with pytest.raises(ValueError, match="nulled space"):
        detect.evidence_map(Y, op, W, Q_(op.grid, "um"), sigma, "centroid")


def test_residual_snr_db_reads_rho_agg(op, W):
    theta, _ = _theta("centroid")
    Y, sigma, _, _ = assemble(op, W, [theta], 48.3, np.random.default_rng(2))
    assert detect.residual_snr_db(W.apply(Y), op, W, Q_(op.grid, "um"), sigma) == pytest.approx(48.3, abs=0.5)
